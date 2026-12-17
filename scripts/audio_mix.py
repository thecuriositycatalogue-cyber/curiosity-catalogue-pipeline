#!/usr/bin/env python3
"""Kokoro-ONNX TTS synthesis (with edge-tts fallback) and beats.json SFX/ambient audio mixer."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import soundfile as sf

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_SFX_DIR = BASE_DIR / "assets/sfx"
DEFAULT_MODELS_DIR = BASE_DIR / "assets/models"
DEFAULT_KOKORO_MODEL = DEFAULT_MODELS_DIR / "kokoro-v1.0.onnx"
DEFAULT_KOKORO_VOICES = DEFAULT_MODELS_DIR / "voices-v1.0.bin"

SFX_EVENT_MAP = {
    "transition": "whoosh.wav",
    "scene_transition": "whoosh.wav",
    "whoosh": "whoosh.wav",
    "insight": "ding.wav",
    "ding": "ding.wav",
    "twist": "scratch.wav",
    "plot_twist": "scratch.wav",
    "interrupt": "scratch.wav",
    "scratch": "scratch.wav",
    "impact": "thud.wav",
    "reveal": "thud.wav",
    "thud": "thud.wav",
    "tick": "typewriter_tick.wav",
    "typewriter": "typewriter_tick.wav",
    "typewriter_tick": "typewriter_tick.wav",
}
SUPPRESSED_TRANSITION_SFX = {"pop", "pop_in", "callout", "pop.wav"}


def probe_duration(audio_path: Path) -> float:
    """Return audio duration in seconds via ffprobe."""
    res = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(audio_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    return float(res.stdout.strip())


def normalize_lufs(input_audio: Path, output_audio: Path, target_lufs: float = -14.0, stereo: bool = False) -> Path:
    """Normalize audio loudness to target LUFS via FFmpeg loudnorm."""
    if not shutil.which("ffmpeg"):
        if input_audio != output_audio:
            shutil.copyfile(input_audio, output_audio)
        return output_audio

    tmp_out = output_audio.with_suffix(".norm_tmp.wav")
    channels = "2" if stereo else "1"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(input_audio),
            "-af",
            f"loudnorm=I={target_lufs}:TP=-1.5:LRA=11",
            "-ar",
            "48000",
            "-ac",
            channels,
            "-c:a",
            "pcm_s16le",
            str(tmp_out),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    output_audio.parent.mkdir(parents=True, exist_ok=True)
    tmp_out.replace(output_audio)
    return output_audio


def synthesize_tts(
    text: str,
    out_wav: Path,
    voice: str = "am_adam",
    speed: float = 1.03,
    model_path: Path = DEFAULT_KOKORO_MODEL,
    voices_path: Path = DEFAULT_KOKORO_VOICES,
    normalize: bool = True,
    target_lufs: float = -14.0,
) -> dict[str, Any]:
    """Synthesize US English narration with kokoro-onnx (am_adam) or edge-tts fallback."""
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    raw_wav = out_wav.with_suffix(".raw_tts.wav")
    engine = "kokoro-onnx"

    try:
        if not model_path.exists() or not voices_path.exists():
            raise FileNotFoundError(f"Kokoro ONNX model files not found in {model_path.parent}")
        from kokoro_onnx import Kokoro

        kokoro = Kokoro(str(model_path), str(voices_path))
        samples, sample_rate = kokoro.create(text, voice=voice, speed=speed, lang="en-us")
        sf.write(str(raw_wav), samples, sample_rate)
    except Exception as exc:
        engine = "edge-tts-fallback"
        edge_bin = shutil.which("edge-tts") or str(Path.home() / ".local/bin/edge-tts")
        if not Path(edge_bin).exists():
            raise RuntimeError(f"kokoro-onnx failed ({exc}) and edge-tts fallback is unavailable.") from exc
        rate_pct = int(round((speed - 1.0) * 100))
        rate_str = f"{rate_pct:+d}%"
        tmp_mp3 = out_wav.with_suffix(".edge_tmp.mp3")
        subprocess.run(
            [edge_bin, "--voice", "en-US-AndrewNeural", f"--rate={rate_str}", "--text", text, "--write-media", str(tmp_mp3)],
            check=True,
            capture_output=True,
            text=True,
        )
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(tmp_mp3), "-ar", "24000", "-ac", "1", "-c:a", "pcm_s16le", str(raw_wav)],
            check=True,
            capture_output=True,
            text=True,
        )
        if tmp_mp3.exists():
            tmp_mp3.unlink()

    try:
        if normalize:
            normalize_lufs(raw_wav, out_wav, target_lufs=target_lufs, stereo=False)
        else:
            raw_wav.replace(out_wav)
    finally:
        if raw_wav.exists() and raw_wav != out_wav:
            raw_wav.unlink()

    return {
        "engine": engine,
        "voice": voice if engine == "kokoro-onnx" else "en-US-AndrewNeural",
        "output": str(out_wav),
        "duration_sec": round(probe_duration(out_wav), 3),
        "normalized_lufs": target_lufs if normalize else None,
    }


def resolve_sfx_file(sfx_name: str, sfx_dir: Path) -> Path | None:
    """Map an event or filename in beats.json to an existing WAV in assets/sfx/, skipping repetitive pop SFX."""
    key = sfx_name.strip().lower()
    if key in {"", "none", "null"} or key in SUPPRESSED_TRANSITION_SFX:
        return None
    mapped = SFX_EVENT_MAP.get(key)
    if not mapped:
        if not key.endswith(".wav"):
            return None
        mapped = key
    candidate = sfx_dir / mapped
    return candidate if candidate.exists() else None


def mix_beats_audio(
    narration_wav: Path,
    beats_json: Path,
    out_audio: Path,
    sfx_dir: Path = DEFAULT_SFX_DIR,
    sfx_db: float = -16.0,
    bed_db: float = -27.0,
    target_lufs: float = -14.0,
) -> Path:
    """Mix narration, looped ambient_bed.wav, and timed SFX events from beats.json."""
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg is required for audio mixing.")

    duration = probe_duration(narration_wav)
    beats_data = json.loads(beats_json.read_text(encoding="utf-8"))
    beats: list[dict[str, Any]] = beats_data.get("beats", beats_data) if isinstance(beats_data, dict) else beats_data

    triggers: list[tuple[float, Path]] = []
    for beat in beats:
        start_sec = float(beat.get("start_sec", 0.0))
        if beat.get("sfx"):
            sfx_path = resolve_sfx_file(str(beat["sfx"]), sfx_dir)
            if sfx_path:
                triggers.append((max(0.0, start_sec), sfx_path))
        for ev in beat.get("sfx_events") or []:
            ev_name = str(ev.get("sfx") or ev.get("type") or "")
            ev_time = float(ev.get("time_sec", start_sec + float(ev.get("offset_sec", 0.0))))
            sfx_path = resolve_sfx_file(ev_name, sfx_dir)
            if sfx_path:
                triggers.append((max(0.0, ev_time), sfx_path))

    norm_narr = out_audio.with_suffix(".narr_norm.wav")
    normalize_lufs(narration_wav, norm_narr, target_lufs=target_lufs, stereo=True)

    try:
        cmd: list[str] = ["ffmpeg", "-y", "-i", str(norm_narr)]
        filter_parts: list[str] = ["[0:a]aformat=sample_rates=48000:channel_layouts=stereo[narr]"]
        mix_labels = ["[narr]"]
        input_idx = 1

        bed_path = sfx_dir / "ambient_bed.wav"
        if bed_path.exists():
            cmd.extend(["-stream_loop", "-1", "-t", f"{duration:.3f}", "-i", str(bed_path)])
            filter_parts.append(
                f"[{input_idx}:a]aformat=sample_rates=48000:channel_layouts=stereo,"
                f"volume={bed_db}dB,afade=t=in:st=0:d=1.0,afade=t=out:st={max(0.0, duration - 1.5):.3f}:d=1.5[bed]"
            )
            mix_labels.append("[bed]")
            input_idx += 1

        for t_sec, sfx_file in triggers[:120]:
            delay_ms = int(round(t_sec * 1000))
            cmd.extend(["-i", str(sfx_file)])
            lbl = f"sfx{input_idx}"
            filter_parts.append(
                f"[{input_idx}:a]aformat=sample_rates=48000:channel_layouts=stereo,"
                f"volume={sfx_db}dB,adelay={delay_ms}|{delay_ms}[{lbl}]"
            )
            mix_labels.append(f"[{lbl}]")
            input_idx += 1

        filter_parts.append(
            f"{''.join(mix_labels)}amix=inputs={len(mix_labels)}:duration=first:normalize=0,"
            f"alimiter=limit=0.95[out]"
        )
        codec_args = (
            ["-c:a", "pcm_s16le"]
            if out_audio.suffix.lower() == ".wav"
            else ["-c:a", "aac", "-b:a", "192k"]
        )
        cmd.extend(["-filter_complex", ";".join(filter_parts), "-map", "[out]", *codec_args, str(out_audio)])

        out_audio.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    finally:
        if norm_narr.exists():
            norm_narr.unlink()

    return out_audio


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthesize kokoro-onnx TTS or mix narration with beats.json SFX.")
    parser.add_argument("--tts-text", help="Synthesize text to WAV using kokoro-onnx (am_adam) + edge-tts fallback")
    parser.add_argument("--tts-out", type=Path, help="Output WAV path when using --tts-text")
    parser.add_argument("--voice", default="am_adam", help="Kokoro voice name (default: am_adam)")
    parser.add_argument("--speed", type=float, default=1.03, help="Speech speed (default: 1.03)")
    parser.add_argument("--no-normalize", action="store_true", help="Skip -14 LUFS loudnorm on TTS output")
    parser.add_argument("--narration", type=Path, help="Master narration WAV/MP3 for mixing")
    parser.add_argument("--beats", type=Path, help="Path to beats.json for mixing")
    parser.add_argument("--out", type=Path, help="Output mixed audio (.wav or .m4a)")
    parser.add_argument("--sfx-dir", type=Path, default=DEFAULT_SFX_DIR)
    parser.add_argument("--sfx-db", type=float, default=-16.0)
    parser.add_argument("--bed-db", type=float, default=-27.0)
    args = parser.parse_args()

    if args.tts_text:
        if not args.tts_out:
            parser.error("--tts-out is required with --tts-text.")
        info = synthesize_tts(
            args.tts_text,
            args.tts_out,
            voice=args.voice,
            speed=args.speed,
            normalize=not args.no_normalize,
        )
        print(json.dumps(info, indent=2))
        return

    if args.narration and args.beats and args.out:
        out = mix_beats_audio(args.narration, args.beats, args.out, sfx_dir=args.sfx_dir, sfx_db=args.sfx_db, bed_db=args.bed_db)
        print(f"Mixed audio written to {out}")
        return

    parser.error("Provide either (--tts-text and --tts-out) or (--narration, --beats, and --out).")


if __name__ == "__main__":
    main()
