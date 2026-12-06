"""Generate TTS audio from a podcast script.

Uses the configured TTS provider to synthesize per-turn MP3 chunks (or the
whole script in one request when supported), concatenates chunks via FFmpeg,
and handles resume (skipping already-generated chunks) as well as retry logic
for transient TTS failures.
"""

import logging
import os
import subprocess
import time
from collections.abc import Sequence
from typing import Any

from . import tts
from .cache import read_cache_json, get_cache_dir, get_cache_path

logger = logging.getLogger(__name__)


def _chunks_dir(cache_dir: str, provider: str) -> str:
    """Return the provider-specific audio chunks directory."""
    return os.path.join(cache_dir, "audio_chunks", provider)


def _concat_list_path(cache_dir: str, provider: str) -> str:
    """Return the provider-specific FFmpeg concat list path."""
    return os.path.join(cache_dir, f"concat_list_{provider}.txt")


def _chunk_path(chunks_dir: str, idx: int) -> str:
    """Return the path for chunk *idx*."""
    return os.path.join(chunks_dir, f"chunk_{idx:04d}.mp3")


def _validate_chunk(chunk_path: str, idx: int) -> None:
    """Raise if chunk *idx* is missing or empty."""
    if not os.path.exists(chunk_path) or os.path.getsize(chunk_path) == 0:
        raise RuntimeError(
            f"TTS produced no output for turn {idx} "
            f"(chunk: {chunk_path}). "
            "The audio file is missing or empty."
        )


def _make_audio_per_turn(
    script: Sequence[dict[str, str]],
    cache_dir: str,
    config: dict[str, Any],
    output_mp3: str,
) -> None:
    """Generate one MP3 chunk per script turn and concatenate them.

    Chunks that already exist on disk (from a previous interrupted run) are
    skipped.
    """
    provider = tts.get_provider(config)
    chunks_dir = _chunks_dir(cache_dir, provider)
    os.makedirs(chunks_dir, exist_ok=True)
    file_list_path = _concat_list_path(cache_dir, provider)

    existing_up_to = -1
    logger.info("Total audio turns: %d", len(script))
    for idx in range(len(script)):
        chunk_path = _chunk_path(chunks_dir, idx)
        if os.path.exists(chunk_path) and os.path.getsize(chunk_path) > 0:
            existing_up_to = idx
        else:
            break

    # start_idx is the first chunk that still needs to be generated.
    # existing_up_to is the last contiguous chunk that already exists,
    # so generation should begin at existing_up_to + 1.
    start_idx = existing_up_to + 1

    if start_idx > 0:
        logger.info(
            "Resuming from turn %d (chunks 0..%d already exist)",
            start_idx, existing_up_to,
        )

    sleep = tts.get_sleep(config)
    with open(file_list_path, "w") as flist:
        for idx in range(start_idx):
            flist.write(
                f"file 'audio_chunks/{provider}/chunk_{idx:04d}.mp3'\n"
            )

        for idx in range(start_idx, len(script)):
            logger.info("Building audio for turn %d", idx)
            chunk_path = _chunk_path(chunks_dir, idx)

            turn = script[idx]
            tts.synthesize(config, turn["text"], turn["host"], chunk_path)
            _validate_chunk(chunk_path, idx)

            flist.write(
                f"file 'audio_chunks/{provider}/chunk_{idx:04d}.mp3'\n"
            )
            time.sleep(sleep)

    cmd = [
        "ffmpeg", "-y", "-f", "concat", "-safe", "0",
        "-i", file_list_path, "-c", "copy", output_mp3,
    ]
    logger.debug("Running command: %s", " ".join(cmd))
    subprocess.run(
        cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE
    )


def _make_audio(
    script: Sequence[dict[str, str]],
    cache_dir: str,
    config: dict[str, Any],
    output_mp3: str,
) -> None:
    """Generate the podcast audio, preferring one request when supported.

    If the provider supports whole-script synthesis and it is enabled, the
    entire script is sent in a single request.  On failure, generation falls
    back to one request per turn.
    """
    provider = tts.get_provider(config)

    if tts.supports_script(config):
        logger.info(
            "Generating entire script with %s TTS in a single request...",
            provider,
        )
        try:
            tts.synthesize_script(config, script, output_mp3)
            if os.path.exists(output_mp3) and os.path.getsize(output_mp3) > 0:
                return
            raise RuntimeError(
                "Single-request TTS produced an empty audio file."
            )
        except Exception as exc:
            logger.warning(
                "Single-request TTS failed; falling back to per-turn "
                "generation: %s",
                exc,
            )
            if os.path.exists(output_mp3):
                try:
                    os.remove(output_mp3)
                except OSError as remove_exc:
                    logger.warning(
                        "Could not remove incomplete audio file %s: %s",
                        output_mp3, remove_exc,
                    )

    _make_audio_per_turn(script, cache_dir, config, output_mp3)


def step_generate_audio(config: dict[str, Any]) -> str:
    """Generate the podcast audio file from the cached script.

    If the audio file already exists in the cache it is returned immediately.
    Otherwise, the script turns are rendered via the configured TTS provider
    and concatenated into a single MP3.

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

    cache_dir = get_cache_dir(config)
    output_mp3 = get_cache_path(config, "audio")

    if os.path.exists(output_mp3):
        logger.info("Loading audio from cache.")
        return output_mp3

    provider = tts.get_provider(config)
    logger.info("Generating natural host audio using %s TTS...", provider)

    _make_audio(script, cache_dir, config, output_mp3)

    logger.info("Audio file complete: %s", output_mp3)
    return output_mp3
