#!/usr/bin/env python3
"""YouTube Explainer Expressive Prosody, Float32 Safety, Dual-Engine TTS Bridge (Chatterbox + Pure-C Qwen3-TTS),
& Broadcast -14 LUFS Mastering for 100% CPU Execution.
"""

from __future__ import annotations

import inspect
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

VOICE_PROSODY_SCHEMA_VERSION = "2.0"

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


def get_tts_engine() -> str:
    """Return active TTS engine: 'chatterbox' (production default) or 'qwen3_tts' (pure-C expressive pilot)."""
    raw = os.environ.get("TTS_ENGINE", "chatterbox").strip().lower()
    return "qwen3_tts" if raw in ("qwen3", "qwen3_tts", "qwen3-tts") else "chatterbox"


def build_qwen3_tts_command(
    text: str,
    out_wav: Path,
    *,
    qwen_bin: str = "qwen3-tts",
    model_dir: str = "",
    qvoice_path: str = "",
    emotion: str = "",
    instruct: str = "",
) -> list[str]:
    """Build pure-C gabriele-mastrapasqua/qwen3-tts CLI command with .qvoice --icl-only & emotion control."""
    cmd = [qwen_bin, "--text", text, "--output", str(out_wav)]
    if model_dir:
        cmd.extend(["--model-dir", model_dir])
    if qvoice_path and Path(qvoice_path).exists():
        cmd.extend(["--voice", qvoice_path, "--icl-only"])
    if emotion:
        cmd.extend(["--emotion", emotion])
    if instruct:
        cmd.extend(["--instruct", instruct])
    return cmd


def synthesize_qwen3_tts(
    text: str,
    out_wav: Path,
    *,
    emotion: str = "",
    instruct: str = "energetic, warm YouTube explainer storyteller",
    timeout_sec: int = 120,
) -> Path | None:
    """Run pure-C qwen3-tts if installed; returns out_wav on success or None so caller falls back cleanly."""
    qwen_bin = os.environ.get("QWEN3_TTS_BIN", "").strip() or shutil.which("qwen3-tts") or ""
    if not qwen_bin:
        return None
    model_dir = os.environ.get("QWEN3_TTS_MODEL_DIR", "").strip()
    qvoice = os.environ.get("QWEN3_QVOICE_PATH", "").strip()
    cmd = build_qwen3_tts_command(
        text,
        out_wav,
        qwen_bin=qwen_bin,
        model_dir=model_dir,
        qvoice_path=qvoice,
        emotion=emotion,
        instruct=instruct,
    )
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec)
        if proc.returncode == 0 and out_wav.exists() and out_wav.stat().st_size > 1024:
            return out_wav
    except Exception:
        pass
    return None


def _cast_wav_item_float32(item: Any) -> Any:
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
    patch_chatterbox_float32(model)
    if not voice_ref or not hasattr(model, "prepare_conditionals"):
        return False
    prep_params = set(inspect.signature(model.prepare_conditionals).parameters.keys())
    prep_kwargs: dict[str, Any] = {}
    if "norm_loudness" in prep_params:
        prep_kwargs["norm_loudness"] = False
    if "exaggeration" in prep_params:
        prep_kwargs["exaggeration"] = 0.82
    model.prepare_conditionals(voice_ref, **prep_kwargs)
    return True


def infer_beat_prosody(text: str, line_index: int, total_lines: int) -> tuple[dict[str, Any], float]:
    low = text.strip().lower()
    is_hook = line_index <= 2
    is_question = low.endswith("?") or any(p in low for p in ("but why", "wait", "ever noticed", "have you ever", "what if"))
    is_reveal = any(p in low for p in ("here's why", "here's the weird", "turns out", "the truth is", "psychologists found", "the real reason", "suddenly"))
    is_emphatic = low.endswith("!")
    is_short_punch = len(low.split()) <= 6

    if is_question:
        return (
            {"temperature": 0.74, "top_p": 0.90, "repetition_penalty": 1.28, "exaggeration": 0.82, "cfg_weight": 0.42},
            0.22,
        )
    if is_hook or is_emphatic or is_short_punch:
        return (
            {"temperature": 0.72, "top_p": 0.89, "repetition_penalty": 1.28, "exaggeration": 0.80, "cfg_weight": 0.43},
            0.12,
        )
    if is_reveal:
        return (
            {"temperature": 0.70, "top_p": 0.88, "repetition_penalty": 1.28, "exaggeration": 0.78, "cfg_weight": 0.44},
            0.18,
        )
    if line_index >= total_lines:
        return (
            {"temperature": 0.68, "top_p": 0.88, "repetition_penalty": 1.28, "exaggeration": 0.76, "cfg_weight": 0.45},
            0.20,
        )
    return (
        {"temperature": 0.68, "top_p": 0.88, "repetition_penalty": 1.30, "exaggeration": 0.75, "cfg_weight": 0.45},
        0.09,
    )


def shape_conversational_text(text: str) -> str:
    s = re.sub(r"\s*[—–]\s*", ", ", text.strip())
    s = re.sub(r"\b(and suddenly|but here's|turns out|the weird part)\b", r"... \1", s, flags=re.IGNORECASE)
    s = re.sub(r"\s{2,}", " ", s).strip()
    return s


def filter_supported_kwargs(model: Any, candidate_kwargs: dict[str, Any], voice_ref: str | None = None) -> dict[str, Any]:
    params = set(inspect.signature(model.generate).parameters.keys())
    kwargs = {k: v for k, v in candidate_kwargs.items() if k in params}
    if voice_ref and "audio_prompt_path" in params:
        kwargs["audio_prompt_path"] = voice_ref
    return kwargs


def apply_warm_commercial_master(raw_wav: Path, out_wav: Path, sample_rate: int = 24000) -> Path:
    """Master raw narration WAV to crisp YouTube explainer quality (-14 LUFS, -1.0 dBTP).
    Uses ffmpeg-normalize linear EBU R128 if USE_FFMPEG_NORMALIZE=1 and binary is present;
    otherwise uses the fast single-pass WARM_COMMERCIAL_AF_CHAIN.
    """
    use_norm = os.environ.get("USE_FFMPEG_NORMALIZE", "0").strip() == "1"
    norm_bin = shutil.which("ffmpeg-normalize") if use_norm else None
    if norm_bin:
        try:
            proc = subprocess.run(
                [
                    norm_bin,
                    str(raw_wav),
                    "-o", str(out_wav),
                    "-f",
                    "-t", "-14.0",
                    "-tp", "-1.0",
                    "-lrt", "6.5",
                    "-ar", str(sample_rate),
                    "-c:a", "pcm_s16le",
                    "-ext", "wav",
                ],
                capture_output=True,
                text=True,
                timeout=120,
            )
            if proc.returncode == 0 and out_wav.exists() and out_wav.stat().st_size > 1024:
                return out_wav
        except Exception:
            pass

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
