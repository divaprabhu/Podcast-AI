"""TTS provider dispatch.

Routes whole-script speech synthesis to a priority-ordered chain of TTS
providers. Failover happens at script level: a provider either builds the
entire script in one request or renders it turn-by-turn and concatenates the
result locally. If it cannot finish the script, the next provider rebuilds the
whole script from scratch.
"""

import hashlib
import json
import logging
import os
import shutil
import subprocess
import time
from collections.abc import Callable, Sequence
from typing import Any

from . import edge, openrouter

logger = logging.getLogger(__name__)

_PROVIDERS: dict[str, Any] = {
    "edge": edge,
    "openrouter": openrouter,
}


def _tts_config(config: dict[str, Any]) -> dict[str, Any]:
    """Return the TTS configuration section."""
    return config.get("tts", {})


def get_retries(config: dict[str, Any]) -> int:
    """Return the number of retries per synthesis call.

    Args:
        config: Runtime configuration dictionary.

    Returns:
        Number of retries after the first attempt (default 1).

    Raises:
        ValueError: If ``tts.retries`` is not a non-negative integer.
    """
    retries = _tts_config(config).get("retries", 1)
    if isinstance(retries, bool) or not isinstance(retries, int) or retries < 0:
        raise ValueError(
            "tts.retries must be a non-negative integer. "
            f"Got: {retries!r}"
        )
    return retries


def get_sleep(config: dict[str, Any]) -> int:
    """Return the delay in seconds between retry attempts.

    Args:
        config: Runtime configuration dictionary.

    Returns:
        Sleep duration in seconds (default 5).
    """
    return _tts_config(config).get("sleep", 5)


def get_timeout(config: dict[str, Any]) -> int:
    """Return the per-call synthesis timeout in seconds."""
    return _tts_config(config).get("timeout", 120)


def get_script_timeout(config: dict[str, Any]) -> int:
    """Return the timeout for whole-script single-request synthesis."""
    return _tts_config(config).get("script_timeout") or get_timeout(config)


def _resolve_chain(config: dict[str, Any]) -> list[tuple[str, Any]]:
    """Resolve the active, priority-ordered TTS provider chain.

    Reads ``tts.models``, skips entries whose ``priority`` is below 1, and
    validates every active entry. Lower priority numbers are tried first;
    entries with equal priority keep their order in the config list.

    Args:
        config: Runtime configuration dictionary.

    Returns:
        A list of ``(provider_name, provider_module)`` tuples.

    Raises:
        ValueError: If no providers are configured, or an active entry is
            invalid.
    """
    models = _tts_config(config).get("models")
    if not isinstance(models, list) or not models:
        raise ValueError(
            "No TTS providers configured. Set at least one entry in "
            "config under tts.models with priority >= 1."
        )

    active: list[tuple[float, int, str, Any]] = []
    for index, entry in enumerate(models):
        if not isinstance(entry, dict):
            raise ValueError(
                f"tts.models[{index}] must be an object. Got: {entry!r}"
            )

        priority = entry.get("priority")
        if (
            isinstance(priority, bool)
            or not isinstance(priority, (int, float))
        ):
            raise ValueError(
                f"tts.models[{index}].priority must be a number. "
                f"Got: {priority!r}"
            )

        # Priority below 1 disables an entry without removing it from config.
        if priority < 1:
            continue

        provider = (entry.get("provider") or "").strip().lower()
        if not provider:
            raise ValueError(
                f"tts.models[{index}] has priority {priority} but no "
                "provider configured."
            )

        provider_module = _PROVIDERS.get(provider)
        if not provider_module:
            raise ValueError(
                f"Unsupported TTS provider: {provider}. "
                f"Supported providers: {', '.join(sorted(_PROVIDERS))}"
            )

        active.append((priority, index, provider, provider_module))

    if not active:
        raise ValueError(
            "No active TTS providers configured. Set tts.models[].priority "
            "to 1 or higher for at least one entry."
        )

    active.sort(key=lambda item: (item[0], item[1]))
    return [(provider, module) for _, _, provider, module in active]


def _remove_partial(path: str) -> None:
    """Remove a partially written audio file, if present."""
    if not os.path.exists(path):
        return
    try:
        os.remove(path)
    except OSError as exc:
        logger.warning("Could not remove partial TTS output %s: %s", path, exc)


def _remove_tree(path: str) -> None:
    """Remove a directory tree, ignoring missing paths."""
    shutil.rmtree(path, ignore_errors=True)


def _validate_audio(path: str, description: str) -> None:
    """Raise if *path* is missing or empty."""
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        raise RuntimeError(
            f"TTS produced no output for {description} (file: {path}). "
            "The audio file is missing or empty."
        )


def _call_with_retries(
    config: dict[str, Any],
    operation: Callable[[], None],
    description: str,
) -> None:
    """Run *operation*, retrying with a flat delay between attempts.

    Args:
        config: Runtime configuration dictionary.
        operation: Callable that performs one synthesis call.
        description: Human-readable label used in log messages.

    Raises:
        Exception: Re-raises the final failure.
    """
    attempts = get_retries(config) + 1
    sleep = get_sleep(config)
    for attempt in range(1, attempts + 1):
        try:
            operation()
            return
        except Exception as exc:
            if attempt < attempts:
                logger.warning(
                    "%s failed (attempt %d/%d): %s. Retrying in %ss",
                    description, attempt, attempts, exc, sleep,
                )
                time.sleep(sleep)
            else:
                logger.warning(
                    "%s failed after %d attempt(s): %s",
                    description, attempts, exc,
                )
                raise


def _supports_script(module: Any, config: dict[str, Any]) -> bool:
    """Return whether *module* can synthesize a whole script in one request."""
    supports = getattr(module, "supports_script", None)
    return bool(supports(config)) if supports else False


def _script_hash(script: Sequence[dict[str, str]]) -> str:
    """Return a stable hash of the script content."""
    payload = json.dumps(list(script), sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _parts_dir(output_path: str, provider: str) -> str:
    """Return the per-provider directory used for turn audio parts."""
    output_dir = os.path.dirname(output_path) or "."
    return os.path.join(output_dir, "audio_parts", provider)


def _prepare_parts_dir(parts_dir: str, script_hash: str) -> None:
    """Create the parts directory, resetting it when the script changed."""
    marker = os.path.join(parts_dir, ".script_hash")
    if os.path.isdir(parts_dir):
        existing = None
        if os.path.exists(marker):
            try:
                with open(marker, encoding="utf-8") as handle:
                    existing = handle.read().strip()
            except OSError:
                existing = None
        if existing != script_hash:
            logger.info(
                "Script changed since the last run; resetting cached audio "
                "parts in %s", parts_dir,
            )
            _remove_tree(parts_dir)

    os.makedirs(parts_dir, exist_ok=True)
    if not os.path.exists(marker):
        with open(marker, "w", encoding="utf-8") as handle:
            handle.write(script_hash)


def _part_path(parts_dir: str, idx: int) -> str:
    return os.path.join(parts_dir, f"chunk_{idx:04d}.mp3")


def _render_per_turn(
    config: dict[str, Any],
    provider: str,
    module: Any,
    script: Sequence[dict[str, str]],
    output_path: str,
    parts_dir: str,
) -> None:
    """Synthesize each turn, resuming completed parts, then concatenate."""
    timeout = get_timeout(config)

    for idx, turn in enumerate(script):
        part_path = _part_path(parts_dir, idx)
        if os.path.exists(part_path) and os.path.getsize(part_path) > 0:
            logger.debug(
                "Reusing cached turn %d/%d for %s", idx + 1, len(script), provider
            )
            continue

        logger.info(
            "Building audio for turn %d/%d via %s", idx + 1, len(script), provider
        )
        tmp_part = f"{part_path}.part"

        def operation(
            turn: dict[str, str] = turn,
            tmp_part: str = tmp_part,
        ) -> None:
            try:
                module.synthesize(
                    config, turn["text"], turn["host"], tmp_part, timeout
                )
            except Exception:
                _remove_partial(tmp_part)
                raise

        _call_with_retries(
            config, operation, f"TTS turn {idx + 1} via {provider}"
        )
        _validate_audio(tmp_part, f"turn {idx + 1} via {provider}")
        os.replace(tmp_part, part_path)

    _concat_parts(parts_dir, len(script), output_path)


def _concat_parts(parts_dir: str, count: int, output_path: str) -> None:
    """Concatenate numbered turn parts into *output_path* with FFmpeg."""
    list_path = os.path.join(parts_dir, "concat.txt")
    with open(list_path, "w", encoding="utf-8") as flist:
        for idx in range(count):
            path = os.path.abspath(_part_path(parts_dir, idx)).replace(
                "'", "'\\''"
            )
            flist.write(f"file '{path}'\n")

    cmd = [
        "ffmpeg", "-y", "-f", "concat", "-safe", "0",
        "-i", list_path, "-c", "copy", "-f", "mp3", output_path,
    ]
    logger.debug("Running command: %s", " ".join(cmd))
    try:
        subprocess.run(
            cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )
    except subprocess.CalledProcessError as exc:
        stderr = exc.stderr
        if isinstance(stderr, bytes):
            stderr = stderr.decode("utf-8", errors="replace")
        raise RuntimeError(
            "FFmpeg failed to concatenate TTS parts: "
            f"{(stderr or '').strip()[-1000:]}"
        ) from exc


def _render_single_request(
    config: dict[str, Any],
    provider: str,
    module: Any,
    script: Sequence[dict[str, str]],
    output_path: str,
) -> None:
    """Synthesize the whole script in one provider request."""
    timeout = get_script_timeout(config)

    def operation() -> None:
        try:
            module.synthesize_script(config, script, output_path, timeout)
        except Exception:
            _remove_partial(output_path)
            raise

    _call_with_retries(
        config, operation, f"whole-script TTS via {provider}"
    )


def render_script(
    config: dict[str, Any],
    script: Sequence[dict[str, str]],
    output_path: str,
) -> None:
    """Synthesize the entire script using the highest-priority working provider.

    Each provider is given the whole script. A provider that fails to produce
    the complete script is abandoned and the next priority is tried.

    Args:
        config: Runtime configuration dictionary.
        script: Sequence of turn dicts with ``host`` and ``text`` keys.
        output_path: Destination audio file path.

    Raises:
        ValueError: If the script is empty or no provider is configured.
        Exception: The last provider error if every provider fails.
    """
    if not script:
        raise ValueError("Cannot synthesize audio for an empty script.")

    chain = _resolve_chain(config)
    script_hash = _script_hash(script)
    output_dir = os.path.dirname(output_path) or "."
    os.makedirs(output_dir, exist_ok=True)

    last_error: Exception | None = None
    for provider, module in chain:
        tmp_output = f"{output_path}.{provider}.part"
        parts_dir = _parts_dir(output_path, provider)
        try:
            logger.info("Generating entire script with %s TTS...", provider)
            if _supports_script(module, config):
                _render_single_request(
                    config, provider, module, script, tmp_output
                )
            else:
                _prepare_parts_dir(parts_dir, script_hash)
                _render_per_turn(
                    config, provider, module, script, tmp_output, parts_dir
                )

            _validate_audio(tmp_output, f"the script via {provider}")
            os.replace(tmp_output, output_path)
            _remove_tree(parts_dir)
            logger.info("Audio generated with %s TTS.", provider)
            return
        except Exception as exc:
            last_error = exc
            logger.warning(
                "%s TTS failed for the whole script; trying the next "
                "provider: %s", provider, exc,
            )
            _remove_partial(tmp_output)
            _remove_tree(parts_dir)

    if last_error is None:
        raise ValueError("TTS provider chain is empty; nothing to call.")
    raise last_error
