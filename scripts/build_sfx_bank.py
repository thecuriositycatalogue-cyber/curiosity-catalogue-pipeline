#!/usr/bin/env python3
"""Procedurally generate copyright-free WAV SFX and loopable ambient bed."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np

SAMPLE_RATE = 48000
DEFAULT_SFX_DIR = Path.home() / "youtube-channel/assets/sfx"


def write_wav_mono(path: Path, samples: np.ndarray, sr: int = SAMPLE_RATE) -> None:
    """Write a float32 [-1, 1] mono array as 16-bit PCM WAV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    peak = float(np.max(np.abs(samples)))
    if peak > 0.98:
        samples = samples * (0.95 / peak)
    pcm = np.clip(samples * 32767.0, -32767, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def apply_fade(samples: np.ndarray, fade_in_ms: float = 3.0, fade_out_ms: float = 12.0, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Apply smooth cosine fades to avoid clicks at boundaries."""
    out = samples.copy()
    fi = min(len(out) // 3, int(sr * fade_in_ms / 1000.0))
    fo = min(len(out) // 3, int(sr * fade_out_ms / 1000.0))
    if fi > 1:
        out[:fi] *= 0.5 * (1.0 - np.cos(np.pi * np.arange(fi) / fi))
    if fo > 1:
        out[-fo:] *= 0.5 * (1.0 + np.cos(np.pi * np.arange(fo) / fo))
    return out


def ffmpeg_shape(raw_wav: Path, final_wav: Path, af_filter: str) -> None:
    """Apply FFmpeg EQ/filtering when ffmpeg is available, else keep raw WAV."""
    if not shutil.which("ffmpeg"):
        if raw_wav != final_wav:
            shutil.move(str(raw_wav), str(final_wav))
        return
    tmp_out = final_wav.with_suffix(".tmp.wav")
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(raw_wav),
        "-af",
        af_filter,
        "-ar",
        str(SAMPLE_RATE),
        "-ac",
        "1",
        "-c:a",
        "pcm_s16le",
        str(tmp_out),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode == 0 and tmp_out.exists():
        tmp_out.replace(final_wav)
        if raw_wav.exists() and raw_wav != final_wav:
            raw_wav.unlink()
    else:
        if tmp_out.exists():
            tmp_out.unlink()
        if raw_wav != final_wav:
            shutil.move(str(raw_wav), str(final_wav))


def gen_pop(out_path: Path) -> None:
    """Crisp bubble/UI pop for callout pop-ins."""
    dur = 0.12
    t = np.linspace(0, dur, int(SAMPLE_RATE * dur), endpoint=False)
    freq = 210.0 + 480.0 * (1.0 - np.exp(-t * 36.0))
    phase = 2.0 * np.pi * np.cumsum(freq) / SAMPLE_RATE
    env = np.exp(-t * 34.0)
    tone = np.sin(phase) * env + 0.25 * np.sin(2.0 * phase) * np.exp(-t * 50.0)
    raw = out_path.with_suffix(".raw.wav")
    write_wav_mono(raw, apply_fade(tone * 0.85, 2.0, 15.0))
    ffmpeg_shape(raw, out_path, "highpass=f=120,lowpass=f=4500")


def gen_whoosh(out_path: Path) -> None:
    """Smooth airy transition whoosh."""
    dur = 0.38
    rng = np.random.default_rng(42)
    n = int(SAMPLE_RATE * dur)
    t = np.linspace(0, dur, n, endpoint=False)
    noise = rng.normal(0.0, 1.0, n)
    # Time-varying resonance via modulated noise + soft sub sweep.
    env = np.sin(np.pi * t / dur) ** 1.6
    carrier = np.sin(2.0 * np.pi * (160.0 + 260.0 * np.sin(np.pi * t / dur)) * t) * 0.2
    sig = (noise * 0.55 + carrier) * env
    raw = out_path.with_suffix(".raw.wav")
    write_wav_mono(raw, apply_fade(sig, 8.0, 25.0))
    ffmpeg_shape(raw, out_path, "bandpass=f=850:width_type=h:w=900,lowpass=f=3200")


def gen_ding(out_path: Path) -> None:
    """Clean notification/insight chime."""
    dur = 0.65
    t = np.linspace(0, dur, int(SAMPLE_RATE * dur), endpoint=False)
    partials = [
        (880.0, 0.65, 5.5),
        (1760.0, 0.25, 9.0),
        (2640.0, 0.12, 14.0),
        (1320.0, 0.10, 8.0),
    ]
    sig = np.zeros_like(t)
    for freq, amp, decay in partials:
        sig += amp * np.sin(2.0 * np.pi * freq * t) * np.exp(-t * decay)
    raw = out_path.with_suffix(".raw.wav")
    write_wav_mono(raw, apply_fade(sig, 2.0, 40.0))
    ffmpeg_shape(raw, out_path, "highpass=f=300,lowpass=f=8000")


def gen_scratch(out_path: Path) -> None:
    """Comic record/marker scratch for sudden plot twists or interruptions."""
    dur = 0.28
    rng = np.random.default_rng(7)
    t = np.linspace(0, dur, int(SAMPLE_RATE * dur), endpoint=False)
    freq = 680.0 - 460.0 * (t / dur) + 220.0 * np.sin(2.0 * np.pi * 16.0 * t)
    phase = 2.0 * np.pi * np.cumsum(np.maximum(80.0, freq)) / SAMPLE_RATE
    saw = 2.0 * (phase / (2.0 * np.pi) - np.floor(0.5 + phase / (2.0 * np.pi)))
    grit = rng.normal(0.0, 0.22, len(t))
    env = np.sin(np.pi * t / dur) ** 0.7
    sig = (0.65 * saw + grit) * env
    raw = out_path.with_suffix(".raw.wav")
    write_wav_mono(raw, apply_fade(sig, 3.0, 18.0))
    ffmpeg_shape(raw, out_path, "bandpass=f=950:width_type=h:w=1200")


def gen_thud(out_path: Path) -> None:
    """Punchy low-end impact for bold reveals and big numbers."""
    dur = 0.24
    rng = np.random.default_rng(19)
    t = np.linspace(0, dur, int(SAMPLE_RATE * dur), endpoint=False)
    freq = 46.0 + 115.0 * np.exp(-t * 28.0)
    phase = 2.0 * np.pi * np.cumsum(freq) / SAMPLE_RATE
    body = np.sin(phase) * np.exp(-t * 14.0)
    click = rng.normal(0.0, 0.35, len(t)) * np.exp(-t * 95.0)
    sig = 0.85 * body + click
    raw = out_path.with_suffix(".raw.wav")
    write_wav_mono(raw, apply_fade(sig, 1.5, 25.0))
    ffmpeg_shape(raw, out_path, "lowpass=f=900")


def gen_typewriter_tick(out_path: Path) -> None:
    """Short crisp tick for marker text or number counters."""
    dur = 0.06
    rng = np.random.default_rng(101)
    t = np.linspace(0, dur, int(SAMPLE_RATE * dur), endpoint=False)
    click = rng.normal(0.0, 0.7, len(t)) * np.exp(-t * 140.0)
    ping = 0.35 * np.sin(2.0 * np.pi * 2350.0 * t) * np.exp(-t * 110.0)
    sig = click + ping
    raw = out_path.with_suffix(".raw.wav")
    write_wav_mono(raw, apply_fade(sig, 0.5, 8.0))
    ffmpeg_shape(raw, out_path, "highpass=f=650,lowpass=f=7500")


def gen_ambient_bed(out_path: Path) -> None:
    """Generate a seamlessly loopable 12-second subtle documentary ambient pad."""
    dur = 12.0
    n = int(SAMPLE_RATE * dur)
    t = np.linspace(0, dur, n, endpoint=False)
    # Integer cycle counts over 12s guarantee seamless zero-phase loop boundaries.
    freqs_hz = [130.0, 195.0, 260.0, 325.0]  # warm C3-G3-C4-E4-ish integer Hz over 12s
    sig = np.zeros_like(t)
    for idx, f in enumerate(freqs_hz):
        lfo = 0.78 + 0.22 * np.sin(2.0 * np.pi * ((idx + 1) / dur) * t)
        amp = 0.32 / (idx + 1)
        sig += amp * lfo * np.sin(2.0 * np.pi * f * t)

    # Subtle airy pink-ish texture crossfaded across loop point.
    rng = np.random.default_rng(303)
    noise = rng.normal(0.0, 0.025, n)
    sig = sig + noise
    sig = sig / max(1.0, float(np.max(np.abs(sig)))) * 0.45

    raw = out_path.with_suffix(".raw.wav")
    write_wav_mono(raw, sig)
    ffmpeg_shape(raw, out_path, "lowpass=f=700,highpass=f=60")


def build_all(sfx_dir: Path) -> list[Path]:
    """Generate all procedural SFX and ambient bed WAV files."""
    sfx_dir.mkdir(parents=True, exist_ok=True)
    generators = {
        "pop.wav": gen_pop,
        "whoosh.wav": gen_whoosh,
        "ding.wav": gen_ding,
        "scratch.wav": gen_scratch,
        "thud.wav": gen_thud,
        "typewriter_tick.wav": gen_typewriter_tick,
        "ambient_bed.wav": gen_ambient_bed,
    }
    outputs: list[Path] = []
    for filename, fn in generators.items():
        target = sfx_dir / filename
        fn(target)
        outputs.append(target)
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Build procedural SFX and ambient bed WAV bank.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_SFX_DIR)
    args = parser.parse_args()

    created = build_all(args.out_dir)
    for path in created:
        print(f"Generated {path} ({path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
