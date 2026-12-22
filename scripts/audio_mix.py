#!/usr/bin/env python3
"""Kokoro-ONNX TTS synthesis (with edge-tts fallback) and beats.json SFX/ambient audio mixer."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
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
NONVERBAL_SILENT_CUES = {"", "none", "null", "pause_beat", "pause"}
DEFAULT_CUE_GAIN_DB = -20.0
DEFAULT_CUE_FADE_MS = 20
DEFAULT_MIN_CUE_BEAT_GAP = 4
INLINE_CUE_PATTERN = re.compile(
    r"\[\s*(sigh|inhale|chuckle|pause_beat|pause)\s*\]",
    flags=re.IGNORECASE,
)


ORPHEUS_EMOTION_TAG_PATTERN = re.compile(
    r"<\s*(?:chuckle|sigh|gasp|laugh|groan)\s*>",
    flags=re.IGNORECASE,
)


def strip_emotion_tags(text: str) -> str:
    """Remove inline Orpheus emotion tags (<chuckle>, <sigh>, <gasp>, <laugh>, <groan>) cleanly."""
    cleaned = ORPHEUS_EMOTION_TAG_PATTERN.sub(" ", str(text or ""))
    cleaned = re.sub(r"\s+", " ", cleaned)
    return re.sub(r"\s+([,.!?;:])", r"\1", cleaned).strip()


def strip_inline_cues(text: str) -> str:
    """Strip inline bracketed non-verbal cues and Orpheus emotion tags before sending text to TTS."""
    cleaned = INLINE_CUE_PATTERN.sub(" ", text)
    return strip_emotion_tags(cleaned)


def load_sfx_manifest(sfx_dir: Path = DEFAULT_SFX_DIR) -> dict[str, Any]:
    """Load assets/sfx/manifest.json cleanly; return empty mapping when missing."""
    manifest_path = sfx_dir / "manifest.json"
    if not manifest_path.exists():
        return {"defaults": {}, "cues": {}}
    try:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            return raw
    except (OSError, json.JSONDecodeError) as exc:
        print(f"Warning: failed to read {manifest_path}: {exc}", file=sys.stderr, flush=True)
    return {"defaults": {}, "cues": {}}


def resolve_sfx_cue_file(
    cue_name: str,
    sfx_dir: Path,
    manifest: dict[str, Any] | None = None,
) -> tuple[Path | None, float, int]:
    """Resolve a non-verbal cue via manifest.json to (path, gain_db, fade_ms), skipping cleanly if absent."""
    data = manifest if manifest is not None else load_sfx_manifest(sfx_dir)
    defaults = data.get("defaults") or {}
    default_gain = float(defaults.get("gain_db", DEFAULT_CUE_GAIN_DB))
    default_fade = int(defaults.get("fade_ms", DEFAULT_CUE_FADE_MS))

    key = cue_name.strip().lower().strip("[]")
    if key in NONVERBAL_SILENT_CUES:
        return None, default_gain, default_fade

    cues_map = data.get("cues") or {}
    entry = cues_map.get(key)
    if not isinstance(entry, dict):
        print(f"Warning: unknown non-verbal SFX cue {key!r}; skipping cleanly.", file=sys.stderr, flush=True)
        return None, default_gain, default_fade

    gain_db = float(entry.get("gain_db", default_gain))
    fade_ms = max(0, int(entry.get("fade_ms", default_fade)))
    rel_file = entry.get("file")
    if not rel_file:
        return None, gain_db, fade_ms

    primary = sfx_dir / str(rel_file)
    candidates = [primary]
    if primary.suffix.lower() == ".wav":
        candidates.append(primary.with_suffix(".mp3"))
    elif primary.suffix.lower() == ".mp3":
        candidates.append(primary.with_suffix(".wav"))

    for cand in candidates:
        if cand.exists() and cand.stat().st_size > 0:
            return cand, gain_db, fade_ms

    print(
        f"Warning: non-verbal SFX clip for cue {key!r} not found at {primary}; skipping cleanly.",
        file=sys.stderr,
        flush=True,
    )
    return None, gain_db, fade_ms


def filter_nonverbal_cues(
    cues: list[dict[str, Any]],
    min_beat_gap: int = DEFAULT_MIN_CUE_BEAT_GAP,
) -> list[dict[str, Any]]:
    """Keep non-verbal cues understated: at most 1 audible cue per min_beat_gap beats."""
    gap = max(1, int(min_beat_gap))
    ordered = sorted(
        cues,
        key=lambda c: (
            int(c.get("timestamp_ms", round(float(c.get("time_sec", 0.0)) * 1000))),
            int(c.get("beat_id", 0)),
        ),
    )
    kept: list[dict[str, Any]] = []
    last_beat_id: int | None = None
    for item in ordered:
        cue_name = str(item.get("cue") or "").strip().lower().strip("[]")
        if cue_name in NONVERBAL_SILENT_CUES:
            continue
        bid = int(item.get("beat_id", 0))
        if last_beat_id is not None and (bid - last_beat_id) < gap:
            continue
        kept.append(item)
        last_beat_id = bid
    return kept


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
    text = strip_inline_cues(text)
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
    audio_cues_json: Path | None = None,
    cue_db: float | None = None,
    cue_fade_ms: int | None = None,
    min_cue_beat_gap: int | None = None,
) -> Path:
    """Mix narration, looped ambient_bed.wav, story SFX, and subtle non-verbal audio cues."""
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

    manifest = load_sfx_manifest(sfx_dir)
    manifest_defaults = manifest.get("defaults") or {}
    effective_gap = int(
        min_cue_beat_gap
        if min_cue_beat_gap is not None
        else manifest_defaults.get("min_beat_gap", DEFAULT_MIN_CUE_BEAT_GAP)
    )

    cues_path = audio_cues_json if audio_cues_json is not None else (beats_json.parent / "audio_cues.json")
    raw_cues: list[dict[str, Any]] = []
    if cues_path and cues_path.exists():
        cues_payload = json.loads(cues_path.read_text(encoding="utf-8"))
        raw_cues = list(cues_payload.get("cues", cues_payload) if isinstance(cues_payload, dict) else cues_payload)

    cue_triggers: list[tuple[int, Path, float, int]] = []
    for item in filter_nonverbal_cues(raw_cues, min_beat_gap=effective_gap):
        cue_name = str(item.get("cue") or "")
        clip_path, gain_db, fade_ms = resolve_sfx_cue_file(cue_name, sfx_dir, manifest=manifest)
        if not clip_path:
            continue
        if cue_db is not None:
            gain_db = float(cue_db)
        gain_db = max(-22.0, min(-18.0, gain_db))
        if cue_fade_ms is not None:
            fade_ms = max(0, int(cue_fade_ms))
        delay_ms = max(0, int(item.get("timestamp_ms", round(float(item.get("time_sec", 0.0)) * 1000))))
        cue_triggers.append((delay_ms, clip_path, gain_db, fade_ms))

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

        for delay_ms, cue_file, gain_db, fade_ms in cue_triggers[:60]:
            cmd.extend(["-i", str(cue_file)])
            lbl = f"cue{input_idx}"
            fade_sec = max(0.0, fade_ms / 1000.0)
            fade_chain = ""
            if fade_sec > 0.0:
                try:
                    clip_dur = probe_duration(cue_file)
                except Exception:
                    clip_dur = 0.0
                if clip_dur > fade_sec * 2.0:
                    fade_out_start = max(0.0, clip_dur - fade_sec)
                    fade_chain = f",afade=t=in:st=0:d={fade_sec:.3f},afade=t=out:st={fade_out_start:.3f}:d={fade_sec:.3f}"
                else:
                    fade_chain = f",afade=t=in:st=0:d={fade_sec:.3f}"
            filter_parts.append(
                f"[{input_idx}:a]aformat=sample_rates=48000:channel_layouts=stereo,"
                f"volume={gain_db:.1f}dB{fade_chain},adelay={delay_ms}|{delay_ms}[{lbl}]"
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
    parser.add_argument("--audio-cues", type=Path, help="Optional audio_cues.json for non-verbal SFX splicing")
    parser.add_argument("--cue-db", type=float, default=None, help="Override non-verbal cue gain in dB (clamped to -22..-18)")
    parser.add_argument("--cue-fade-ms", type=int, default=None, help="Fade-in/out duration for non-verbal cues (default: 20ms)")
    parser.add_argument("--min-cue-beat-gap", type=int, default=None, help="Minimum beats between audible non-verbal cues (default: 4)")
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
        out = mix_beats_audio(
            args.narration,
            args.beats,
            args.out,
            sfx_dir=args.sfx_dir,
            sfx_db=args.sfx_db,
            bed_db=args.bed_db,
            audio_cues_json=args.audio_cues,
            cue_db=args.cue_db,
            cue_fade_ms=args.cue_fade_ms,
            min_cue_beat_gap=args.min_cue_beat_gap,
        )
        print(f"Mixed audio written to {out}")
        return

    parser.error("Provide either (--tts-text and --tts-out) or (--narration, --beats, and --out).")


if __name__ == "__main__":
    main()
