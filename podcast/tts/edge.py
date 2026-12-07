"""Edge TTS provider.

Wraps the ``edge-tts`` library for per-turn speech synthesis.

Edge TTS permits only a single ``<voice>`` (and a single ``<prosody>``) per
request, so a multi-host script cannot be synthesized in one API call. The
dispatcher renders each turn separately and concatenates the parts locally.
"""

import asyncio
import logging
from typing import Any

import edge_tts

logger = logging.getLogger(__name__)


def _provider_config(config: dict[str, Any]) -> dict[str, Any]:
    """Return the edge-tts provider configuration."""
    return config.get("tts", {}).get("providers", {}).get("edge", {})


def _voice_config(config: dict[str, Any], host: str) -> dict[str, Any]:
    """Return the voice settings for *host*.

    Args:
        config: Runtime configuration dictionary.
        host: Host identifier, ``"Male"`` or ``"Female"``.

    Returns:
        Voice settings dict containing at least a ``voice`` key.

    Raises:
        ValueError: If no voice is configured for the host.
    """
    voice_cfg = _provider_config(config).get(host.lower())
    if not isinstance(voice_cfg, dict) or not voice_cfg.get("voice"):
        raise ValueError(
            f"Missing edge TTS voice configuration for host {host!r}. "
            "Set tts.providers.edge.male.voice and "
            "tts.providers.edge.female.voice."
        )
    return voice_cfg


def supports_script(config: dict[str, Any]) -> bool:
    """Return whether Edge TTS can synthesize a whole script in one request.

    Always ``False``: the service only accepts one voice per request, so the
    dispatcher renders multi-host scripts turn by turn.
    """
    return False


def synthesize(
    config: dict[str, Any],
    text: str,
    host: str,
    output_path: str,
    timeout: int,
) -> None:
    """Synthesize *text* with edge-tts and write it to *output_path*.

    Args:
        config: Runtime configuration dictionary.
        text: Text to synthesize.
        host: Host identifier, ``"Male"`` or ``"Female"``.
        output_path: Destination MP3 path.
        timeout: Maximum seconds to wait for the synthesis request.

    Raises:
        ValueError: If the host voice is not configured.
        asyncio.TimeoutError: If the request exceeds *timeout*.
    """
    voice_cfg = _voice_config(config, host)
    voice = voice_cfg["voice"]
    rate = voice_cfg.get("rate", "+0%")
    pitch = voice_cfg.get("pitch", "+0Hz")

    async def _run() -> None:
        communicate = edge_tts.Communicate(text, voice, rate=rate, pitch=pitch)
        await asyncio.wait_for(communicate.save(output_path), timeout=timeout)

    asyncio.run(_run())
