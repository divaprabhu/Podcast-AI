"""TTS provider dispatch.

Routes speech synthesis to the configured provider module. Supports both
per-turn synthesis and optional whole-script synthesis when the provider can
handle multi-speaker input in a single request.
"""

import logging
import os
import time
from collections.abc import Callable, Sequence
from typing import Any

from . import edge, openrouter

logger = logging.getLogger(__name__)

_PROVIDERS: dict[str, Any] = {
    "edge": edge,
    "openrouter": openrouter,
}


def _default_config(config: dict[str, Any]) -> dict[str, Any]:
    """Return the common TTS configuration section."""
    return config.get("tts", {}).get("default", {})


def _resolve(config: dict[str, Any]) -> tuple[str, Any]:
    """Resolve the configured provider name and module.

    Args:
        config: Runtime configuration dictionary.

    Returns:
        A tuple ``(provider_name, provider_module)``.

    Raises:
        ValueError: If the configured provider is unsupported.
    """
    provider = (_default_config(config).get("provider") or "edge").lower()
    module = _PROVIDERS.get(provider)
    if module is None:
        raise ValueError(f"Unsupported TTS provider: {provider}")
    return provider, module


def get_provider(config: dict[str, Any]) -> str:
    """Return the configured TTS provider name.

    Args:
        config: Runtime configuration dictionary.

    Returns:
        Lower-cased provider name.
    """
    return _resolve(config)[0]


def get_sleep(config: dict[str, Any]) -> int:
    """Return the delay in seconds between TTS calls and retry attempts.

    Args:
        config: Runtime configuration dictionary.

    Returns:
        Sleep duration in seconds (default 5).
    """
    return _default_config(config).get("sleep", 5)


def _remove_partial(path: str) -> None:
    """Remove a partially written audio file, if present."""
    if not os.path.exists(path):
        return
    try:
        os.remove(path)
    except OSError as exc:
        logger.warning("Could not remove partial TTS output %s: %s", path, exc)


def _call_with_retries(
    config: dict[str, Any],
    operation: Callable[[], None],
    description: str,
    attempts: int = 3,
) -> None:
    """Run *operation* with exponential backoff retries.

    Args:
        config: Runtime configuration dictionary.
        operation: Callable that performs the synthesis.
        description: Human-readable label used in log messages.
        attempts: Maximum number of attempts.

    Raises:
        Exception: Re-raises the final failure.
    """
    sleep = get_sleep(config)
    for attempt in range(attempts):
        try:
            operation()
            return
        except Exception as exc:
            if attempt == attempts - 1:
                raise
            failure_sleep = sleep ** attempt
            logger.warning(
                "%s failed (attempt %d/%d): %s. Retrying after %ss",
                description, attempt + 1, attempts, exc, failure_sleep,
            )
            time.sleep(failure_sleep)


def synthesize(
    config: dict[str, Any],
    text: str,
    host: str,
    output_path: str,
) -> None:
    """Synthesize a single script turn to *output_path*.

    Args:
        config: Runtime configuration dictionary.
        text: Text to synthesize.
        host: Host identifier, ``"Male"`` or ``"Female"``.
        output_path: Destination audio file path.

    Raises:
        ValueError: If the provider is unsupported or misconfigured.
        Exception: If synthesis fails after retries.
    """
    provider, module = _resolve(config)
    timeout = _default_config(config).get("timeout", 120)

    def operation() -> None:
        try:
            module.synthesize(config, text, host, output_path, timeout)
        except Exception:
            _remove_partial(output_path)
            raise

    _call_with_retries(
        config, operation, f"TTS synthesis via {provider}", attempts=3
    )


def supports_script(config: dict[str, Any]) -> bool:
    """Return whether the configured provider supports whole-script synthesis.

    Args:
        config: Runtime configuration dictionary.

    Returns:
        ``True`` when the provider can synthesize the entire script in one
        request.
    """
    _provider, module = _resolve(config)
    supports = getattr(module, "supports_script", None)
    return bool(supports(config)) if supports else False


def synthesize_script(
    config: dict[str, Any],
    script: Sequence[dict[str, str]],
    output_path: str,
) -> None:
    """Synthesize an entire script in one provider request.

    Args:
        config: Runtime configuration dictionary.
        script: Sequence of turn dicts with ``host`` and ``text`` keys.
        output_path: Destination audio file path.

    Raises:
        NotImplementedError: If the provider does not support whole-script
            synthesis.
        Exception: If synthesis fails after retries.
    """
    provider, module = _resolve(config)
    supports = getattr(module, "supports_script", None)
    if not supports or not supports(config):
        raise NotImplementedError(
            f"TTS provider '{provider}' does not support whole-script synthesis"
        )

    timeout = (
        _default_config(config).get("script_timeout")
        or _default_config(config).get("timeout", 120)
    )

    def operation() -> None:
        try:
            module.synthesize_script(config, script, output_path, timeout)
        except Exception:
            _remove_partial(output_path)
            raise

    _call_with_retries(
        config,
        operation,
        f"whole-script TTS synthesis via {provider}",
        attempts=2,
    )
