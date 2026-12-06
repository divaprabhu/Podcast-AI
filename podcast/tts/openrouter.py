"""OpenRouter TTS provider.

Wraps OpenRouter's OpenAI-compatible ``/api/v1/audio/speech`` endpoint.
Supports both per-turn synthesis and whole-script multi-speaker synthesis.
"""

import logging
import os
from collections.abc import Sequence
from typing import Any

import requests

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL: str = "https://openrouter.ai"
DEFAULT_RESPONSE_FORMAT: str = "mp3"


def _provider_config(config: dict[str, Any]) -> dict[str, Any]:
    """Return the OpenRouter TTS provider configuration."""
    return config.get("tts", {}).get("providers", {}).get("openrouter", {})


def _resolve_model_and_format(cfg: dict[str, Any]) -> tuple[str, str]:
    """Validate and return the configured model and response format."""
    model = cfg.get("model")
    if not model:
        raise ValueError(
            "Missing OpenRouter TTS model. "
            "Set tts.providers.openrouter.model."
        )
    response_format = cfg.get("response_format", DEFAULT_RESPONSE_FORMAT)
    if response_format != "mp3":
        raise ValueError(
            "The podcast audio pipeline only supports mp3 TTS output; "
            "set tts.providers.openrouter.response_format to 'mp3'."
        )
    return model, response_format


def _voice_for_host(cfg: dict[str, Any], host: str) -> str:
    """Return the configured voice ID for *host*.

    Args:
        cfg: OpenRouter TTS provider configuration.
        host: Host identifier, ``"Male"`` or ``"Female"``.

    Returns:
        Provider-specific voice identifier.

    Raises:
        ValueError: If no voice is configured for the host.
    """
    voice_cfg = cfg.get(host.lower())
    if not isinstance(voice_cfg, dict) or not voice_cfg.get("voice"):
        raise ValueError(
            f"Missing OpenRouter TTS voice for host {host!r}. "
            "Set tts.providers.openrouter.male.voice and "
            "tts.providers.openrouter.female.voice."
        )
    return voice_cfg["voice"]


def _request_audio(
    config: dict[str, Any],
    payload: dict[str, Any],
    timeout: int,
) -> bytes:
    """Send a speech request to OpenRouter and return the audio bytes.

    Args:
        config: Runtime configuration dictionary.
        payload: JSON request body.
        timeout: Maximum seconds to wait for the request.

    Returns:
        Raw audio response bytes.

    Raises:
        ValueError: If ``OPENROUTER_API_KEY`` is missing.
        RuntimeError: If the API returns an error or non-audio response.
        requests.RequestException: On network failure.
    """
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise ValueError("OPENROUTER_API_KEY missing from environment.")

    cfg = _provider_config(config)
    base_url = cfg.get("base_url", DEFAULT_BASE_URL).rstrip("/")
    api_url = f"{base_url}/api/v1/audio/speech"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    response = requests.post(
        api_url, headers=headers, json=payload, timeout=timeout
    )
    if not response.ok:
        raise RuntimeError(
            f"OpenRouter TTS request failed ({response.status_code}): "
            f"{response.text[:1000]}"
        )

    content_type = response.headers.get("Content-Type", "")
    if not content_type.startswith("audio/"):
        raise RuntimeError(
            "OpenRouter TTS returned a non-audio response "
            f"({content_type or 'unknown content type'}): "
            f"{response.text[:500]}"
        )
    if not response.content:
        raise RuntimeError("OpenRouter TTS returned empty audio.")
    return response.content


def _write_audio(output_path: str, data: bytes) -> None:
    """Write *data* to *output_path* atomically."""
    directory = os.path.dirname(output_path) or "."
    os.makedirs(directory, exist_ok=True)
    tmp_path = f"{output_path}.part"
    try:
        with open(tmp_path, "wb") as f:
            f.write(data)
        os.replace(tmp_path, output_path)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError as exc:
                logger.warning(
                    "Could not remove temporary audio file %s: %s",
                    tmp_path, exc,
                )


def supports_script(config: dict[str, Any]) -> bool:
    """Return whether whole-script single-request synthesis is enabled."""
    return bool(_provider_config(config).get("single_request", False))


def synthesize(
    config: dict[str, Any],
    text: str,
    host: str,
    output_path: str,
    timeout: int,
) -> None:
    """Synthesize a single turn with OpenRouter and write it to *output_path*.

    Args:
        config: Runtime configuration dictionary.
        text: Text to synthesize.
        host: Host identifier, ``"Male"`` or ``"Female"``.
        output_path: Destination MP3 path.
        timeout: Maximum seconds to wait for the request.
    """
    cfg = _provider_config(config)
    model, response_format = _resolve_model_and_format(cfg)
    voice_cfg = cfg.get(host.lower(), {})

    payload: dict[str, Any] = {
        "model": model,
        "input": text,
        "voice": _voice_for_host(cfg, host),
        "response_format": response_format,
    }
    if "speed" in voice_cfg:
        payload["speed"] = voice_cfg["speed"]
    if "instructions" in voice_cfg:
        payload["instructions"] = voice_cfg["instructions"]
    if "speed" in cfg:
        payload.setdefault("speed", cfg["speed"])
    if "instructions" in cfg:
        payload.setdefault("instructions", cfg["instructions"])

    data = _request_audio(config, payload, timeout)
    _write_audio(output_path, data)


def synthesize_script(
    config: dict[str, Any],
    script: Sequence[dict[str, str]],
    output_path: str,
    timeout: int,
) -> None:
    """Synthesize the whole script in one multi-speaker request.

    Args:
        config: Runtime configuration dictionary.
        script: Sequence of turn dicts with ``host`` and ``text`` keys.
        output_path: Destination MP3 path.
        timeout: Maximum seconds to wait for the request.
    """
    cfg = _provider_config(config)
    model, response_format = _resolve_model_and_format(cfg)

    turns: list[dict[str, Any]] = []
    for turn in script:
        host = turn["host"]
        voice_cfg = cfg.get(host.lower(), {})
        entry: dict[str, Any] = {
            "text": turn["text"],
            "voice": _voice_for_host(cfg, host),
        }
        if "instructions" in voice_cfg:
            entry["instructions"] = voice_cfg["instructions"]
        turns.append(entry)

    payload: dict[str, Any] = {
        "model": model,
        "input": turns,
        "response_format": response_format,
    }
    if "instructions" in cfg:
        payload["instructions"] = cfg["instructions"]

    speed = cfg.get("speed")
    if speed is None:
        turn_speeds = {
            turn_cfg["speed"]
            for turn_cfg in (
                cfg.get(turn["host"].lower(), {}) for turn in script
            )
            if isinstance(turn_cfg, dict) and "speed" in turn_cfg
        }
        if len(turn_speeds) == 1:
            speed = turn_speeds.pop()
        elif len(turn_speeds) > 1:
            logger.warning(
                "Multiple TTS speeds configured; single-request mode uses "
                "one speed per request, so per-turn speeds are ignored."
            )
    if speed is not None:
        payload["speed"] = speed

    data = _request_audio(config, payload, timeout)
    _write_audio(output_path, data)
