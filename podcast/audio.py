"""Generate TTS audio from a podcast script.

Delegates whole-script synthesis to the TTS dispatcher, which applies the
configured provider priority chain, retries, and script-level failover.
"""

import logging
import os
from typing import Any

from . import tts
from .cache import read_cache_json, get_cache_path

logger = logging.getLogger(__name__)


def _make_audio(
    script: list[dict[str, str]],
    config: dict[str, Any],
    output_mp3: str,
) -> None:
    """Generate the podcast audio with the highest-priority working provider."""
    tts.render_script(config, script, output_mp3)
    if not os.path.exists(output_mp3) or os.path.getsize(output_mp3) == 0:
        raise RuntimeError(
            f"TTS produced no output (file: {output_mp3}). "
            "The audio file is missing or empty."
        )


def step_generate_audio(config: dict[str, Any]) -> str:
    """Generate the podcast audio file from the cached script.

    If the audio file already exists in the cache it is returned immediately.
    Otherwise, the script turns are rendered by the first working provider in
    the configured TTS priority chain.

    Args:
        config: Runtime configuration dictionary.

    Returns:
        Absolute path to the generated (or cached) MP3 file.

    Raises:
        KeyError: If no selected paper or script is found in the cache.
    """
    data = read_cache_json(config)
    if not isinstance(data, dict) or "selected" not in data:
        raise KeyError("No selected paper found in cache")
    paper = data["selected"]

    if isinstance(paper, dict) and paper.get("script"):
        script = paper["script"]
    else:
        raise KeyError(
            "No script found in cache; run the 'script' step first."
        )

    output_mp3 = get_cache_path(config, "audio")

    if os.path.exists(output_mp3):
        logger.info("Loading audio from cache.")
        return output_mp3

    logger.info("Generating natural host audio...")
    _make_audio(script, config, output_mp3)

    logger.info("Audio file complete: %s", output_mp3)
    return output_mp3
