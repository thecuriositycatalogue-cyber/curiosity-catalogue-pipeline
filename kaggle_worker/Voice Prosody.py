#!/usr/bin/env python3
"""YouTube Explainer Expressive Prosody, Float32 Safety, & Crisp Mastering for 100% CPU Chatterbox-Turbo."""

from __future__ import annotations

import inspect
import re
import subprocess
from pathlib import Path
from typing import Any

# Crisp, energetic YouTube explainer FFmpeg mastering chain:
# - atempo=1.06 lifts Lauren's calm audiobook cadence into snappy Veritasium / Ink Explainer pacing
# - subtle presence boost (+2.8 dB @ 3.4 kHz) & warm low-mid body (+2.0 dB @ 190 Hz)
# - broadcast -14 LUFS loudness target
WARM_COMMERCIAL_AF_CHAIN = (
    "highpass=f=80,"
    "equalizer=f=190:t=q:w=1.1:g=2.0,"
    "equalizer=f=420:t=q:w=1.4:g=-1.8,"
    "equalizer=f=3400:t=q:w=1.2:g=2.8,"
    "equalizer=f=6800:t=q:w=1.8:g=-1.6,"
    "treble=g=1.6:f=10500,"
    "acompressor=threshold=-20dB:ratio=3.0:attack=5:release=85:makeup=2.8,"
    "loudnorm=I=-14:TP=-1.0:LRA=6.5"
)


def _cast_wav_item_float32(item: Any) -> Any:
    """Force numpy arrays or torch tensors to float32 to prevent Double vs Float crashes."""
    try:
        import numpy as np  # type: ignore

        if isinstance(item, np.ndarray):
            return item.astype(np.float32, copy=False)
    except Exception:
        pass
    try:
        import torch  # type: ignore

        if isinstance(item, torch.Tensor):
            return item.to(dtype=torch.float32)
    except Exception:
        pass
    return item


def patch_chatterbox_float32(model: Any) -> None:
    """Guard Chatterbox's s3tokenizer & voice encoder against float64 arrays from pyloudnorm/librosa."""
    s3gen = getattr(model, "s3gen", None)
    tok = getattr(s3gen, "tokenizer", None) if s3gen is not None else None
    if tok is not None and hasattr(tok, "forward") and not getattr(tok, "_f32_patched", False):
        orig_forward = tok.forward

        def _safe_forward(wavs: Any, *args: Any, **kwargs: Any) -> Any:
            if isinstance(wavs, (list, tuple)):
                wavs = [_cast_wav_item_float32(w) for w in wavs]
            else:
                wavs = _cast_wav_item_float32(wavs)
            return orig_forward(wavs, *args, **kwargs)

        tok.forward = _safe_forward  # type: ignore[method-assign]
        tok._f32_patched = True

    ve = getattr(model, "ve", None)
    if ve is not None and hasattr(ve, "embeds_from_wavs") and not getattr(ve, "_f32_patched", False):
        orig_embeds = ve.embeds_from_wavs

        def _safe_embeds(wavs: Any, *args: Any, **kwargs: Any) -> Any:
            if isinstance(wavs, (list, tuple)):
                wavs = [_cast_wav_item_float32(w) for w in wavs]
            else:
                wavs = _cast_wav_item_float32(wavs)
            return orig_embeds(wavs, *args, **kwargs)

        ve.embeds_from_wavs = _safe_embeds  # type: ignore[method-assign]
        ve._f32_patched = True


def prepare_chatterbox_voice_ref_float32(model: Any, voice_ref: str | None) -> bool:
    """Patch float32 safety and pre-compute expressive explainer voice conditionals once before the loop."""
    patch_chatterbox_float32(model)
    if not voice_ref or not hasattr(model, "prepare_conditionals"):
        return False
    prep_params = set(inspect.signature(model.prepare_conditionals).parameters.keys())
    prep_kwargs: dict[str, Any] = {}
    if "norm_loudness" in prep_params:
        # assets/voice_ref.wav is already loudnorm-normalized to -18 LUFS; skipping pyloudnorm avoids float64 promotion
        prep_kwargs["norm_loudness"] = False
    if "exaggeration" in prep_params:
        # Higher exaggeration (0.82) lifts calm voice samples into animated YouTube explainer delivery
        prep_kwargs["exaggeration"] = 0.82
    model.prepare_conditionals(voice_ref, **prep_kwargs)
    return True


def infer_beat_prosody(text: str, line_index: int, total_lines: int) -> tuple[dict[str, Any], float]:
    """Return (chatterbox_generate_kwargs, trailing_pause_sec) tuned for lively YouTube explainer storytelling."""
    low = text.strip().lower()
    is_hook = line_index <= 2
    is_question = low.endswith("?") or any(p in low for p in ("but why", "wait", "ever noticed", "have you ever", "what if"))
    is_reveal = any(p in low for p in ("here's why", "here's the weird", "turns out", "the truth is", "psychologists found", "the real reason", "suddenly"))
    is_emphatic = low.endswith("!")
    is_short_punch = len(low.split()) <= 6

    if is_question:
        return (
            {"temperature": 0.94, "top_p": 0.95, "repetition_penalty": 1.18, "exaggeration": 0.88, "cfg_weight": 0.35},
            0.22,
        )
    if is_hook or is_emphatic or is_short_punch:
        return (
            {"temperature": 0.92, "top_p": 0.94, "repetition_penalty": 1.18, "exaggeration": 0.86, "cfg_weight": 0.36},
            0.12,
        )
    if is_reveal:
        return (
            {"temperature": 0.88, "top_p": 0.93, "repetition_penalty": 1.16, "exaggeration": 0.82, "cfg_weight": 0.38},
            0.18,
        )
    if line_index >= total_lines:
        return (
            {"temperature": 0.88, "top_p": 0.93, "repetition_penalty": 1.16, "exaggeration": 0.80, "cfg_weight": 0.40},
            0.20,
        )
    return (
        {"temperature": 0.86, "top_p": 0.93, "repetition_penalty": 1.15, "exaggeration": 0.78, "cfg_weight": 0.40},
        0.09,
    )


def shape_conversational_text(text: str) -> str:
    """Shape punctuation into crisp, spoken storyteller cadence rather than flat read-aloud prose."""
    s = re.sub(r"\s*[—–]\s*", ", ", text.strip())
    # Add micro-beats before classic explainer pivot phrases so inflection lifts naturally
    s = re.sub(r"\b(and suddenly|but here's|turns out|the weird part)\b", r"... \1", s, flags=re.IGNORECASE)
    s = re.sub(r"\s{2,}", " ", s).strip()
    return s


def filter_supported_kwargs(model: Any, candidate_kwargs: dict[str, Any], voice_ref: str | None = None) -> dict[str, Any]:
    """Filter prosody kwargs against model.generate() signature for cross-version safety."""
    params = set(inspect.signature(model.generate).parameters.keys())
    kwargs = {k: v for k, v in candidate_kwargs.items() if k in params}
    if voice_ref and "audio_prompt_path" in params:
        kwargs["audio_prompt_path"] = voice_ref
    return kwargs


def apply_warm_commercial_master(raw_wav: Path, out_wav: Path, sample_rate: int = 24000) -> Path:
    """Master raw narration WAV to crisp, energetic YouTube explainer quality (-14 LUFS)."""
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