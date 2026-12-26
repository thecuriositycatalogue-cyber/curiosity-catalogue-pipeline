#!/usr/bin/env python3
"""ElevenLabs-style Expressive Prosody & Warm Commercial Mastering for 100% CPU Chatterbox-Turbo."""

from __future__ import annotations

import inspect
import re
import subprocess
from pathlib import Path
from typing import Any

# Warm close-mic commercial / podcast FFmpeg mastering chain (-14 LUFS YouTube broadcast target)
WARM_COMMERCIAL_AF_CHAIN = (
    "highpass=f=75,"
    "equalizer=f=185:t=q:w=1.1:g=2.4,"
    "equalizer=f=420:t=q:w=1.4:g=-1.5,"
    "equalizer=f=3400:t=q:w=1.2:g=2.6,"
    "equalizer=f=6800:t=q:w=1.8:g=-1.8,"
    "treble=g=1.4:f=10500,"
    "acompressor=threshold=-20dB:ratio=2.8:attack=6:release=95:makeup=2.5,"
    "loudnorm=I=-14:TP=-1.0:LRA=7"
)


def infer_beat_prosody(text: str, line_index: int, total_lines: int) -> tuple[dict[str, Any], float]:
    """Return (chatterbox_generate_kwargs, trailing_pause_sec) tuned per narrative beat."""
    low = text.strip().lower()
    is_hook = line_index <= 2
    is_question = low.endswith("?") or any(p in low for p in ("but why", "wait", "ever noticed", "have you ever"))
    is_reveal = any(p in low for p in ("here's why", "turns out", "the truth is", "psychologists found", "the real reason"))
    is_emphatic = low.endswith("!")

    if is_question:
        return (
            {"temperature": 0.86, "top_p": 0.94, "repetition_penalty": 1.18, "exaggeration": 0.74, "cfg_weight": 0.42},
            0.38,
        )
    if is_hook or is_emphatic:
        return (
            {"temperature": 0.84, "top_p": 0.93, "repetition_penalty": 1.18, "exaggeration": 0.72, "cfg_weight": 0.45},
            0.24,
        )
    if is_reveal:
        return (
            {"temperature": 0.78, "top_p": 0.92, "repetition_penalty": 1.16, "exaggeration": 0.65, "cfg_weight": 0.48},
            0.30,
        )
    if line_index >= total_lines:
        return (
            {"temperature": 0.80, "top_p": 0.92, "repetition_penalty": 1.16, "exaggeration": 0.66, "cfg_weight": 0.46},
            0.35,
        )
    return (
        {"temperature": 0.76, "top_p": 0.91, "repetition_penalty": 1.15, "exaggeration": 0.58, "cfg_weight": 0.50},
        0.18,
    )


def shape_conversational_text(text: str) -> str:
    """Shape em-dashes into natural micro-pauses for expressive TTS cadence."""
    return re.sub(r"\s*[—–]\s*", "... ", text.strip())


def filter_supported_kwargs(model: Any, candidate_kwargs: dict[str, Any], voice_ref: str | None = None) -> dict[str, Any]:
    """Filter prosody kwargs against model.generate() signature for cross-version safety."""
    params = set(inspect.signature(model.generate).parameters.keys())
    kwargs = {k: v for k, v in candidate_kwargs.items() if k in params}
    if voice_ref and "audio_prompt_path" in params:
        kwargs["audio_prompt_path"] = voice_ref
    return kwargs


def apply_warm_commercial_master(raw_wav: Path, out_wav: Path, sample_rate: int = 24000) -> Path:
    """Master raw narration WAV to warm close-mic commercial quality (-14 LUFS)."""
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-i", str(raw_wav),
            "-af", WARM_COMMERCIAL_AF_CHAIN,
            "-c:a", "pcm_s16le", "-ar", str(sample_rate), "-ac", "1",
            str(out_wav),
        ],
        check=True,
    )
    return out_wav
