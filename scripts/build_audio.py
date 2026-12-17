#!/usr/bin/env python3
"""Multi-voice neural TTS synthesis (Kokoro-ONNX / Edge-TTS), timecoded beats.json, SRT, and master audio mixer."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = BASE_DIR / "output"
PAUSE_SEC_DEFAULT = 0.28

KOKORO_SPEAKER_MAP = {
    "narrator": "am_michael",
    "michael": "am_michael",
    "adam": "am_adam",
    "quote": "af_heart",
    "female": "af_heart",
    "heart": "af_heart",
    "quote_male": "am_fenrir",
    "researcher": "am_fenrir",
    "study": "am_fenrir",
    "expert": "am_fenrir",
    "fenrir": "am_fenrir",
    "dialogue": "am_adam",
    "stickman": "am_adam",
    "character": "am_adam",
}

EDGE_SPEAKER_MAP = {
    "narrator": "en-US-AndrewNeural",
    "quote": "en-US-AvaNeural",
    "female": "en-US-AvaNeural",
    "quote_male": "en-US-BrianNeural",
    "researcher": "en-US-BrianNeural",
    "study": "en-US-BrianNeural",
    "expert": "en-US-BrianNeural",
    "dialogue": "en-US-GuyNeural",
    "stickman": "en-US-GuyNeural",
    "character": "en-US-GuyNeural",
}


def fmt_srt_ts(sec: float) -> str:
    ms_total = max(0, int(round(sec * 1000)))
    hh = ms_total // 3_600_000
    mm = (ms_total % 3_600_000) // 60_000
    ss = (ms_total % 60_000) // 1000
    ms = ms_total % 1000
    return f"{hh:02d}:{mm:02d}:{ss:02d},{ms:03d}"


def fmt_mmss(sec: float) -> str:
    s = max(0, int(round(sec)))
    return f"{s // 60:02d}:{s % 60:02d}"


def resolve_kokoro_paths(base_dir: Path = BASE_DIR) -> tuple[Path, Path]:
    """Locate cached kokoro-v1.0.onnx and voices-v1.0.bin under assets/models/kokoro or assets/models."""
    candidates = [
        base_dir / "assets/models/kokoro",
        base_dir / "assets/models",
    ]
    for folder in candidates:
        m = folder / "kokoro-v1.0.onnx"
        v = folder / "voices-v1.0.bin"
        if m.exists() and v.exists():
            return m, v
    raise FileNotFoundError(
        "Kokoro ONNX model files not found in assets/models/kokoro/ or assets/models/. "
        "Run .devcontainer/setup.sh to pre-cache kokoro-v1.0.onnx and voices-v1.0.bin."
    )


def create_kokoro_engine(model_path: Path, voices_path: Path, threads: int = 8) -> Any:
    """Instantiate Kokoro-ONNX using an explicit ONNX Runtime SessionOptions intra_op_num_threads."""
    import onnxruntime as ort
    from kokoro_onnx import Kokoro

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = max(1, int(threads))
    opts.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(model_path),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )
    return Kokoro.from_session(session, str(voices_path))


def resolve_voice_for_speaker(speaker: str | None, engine: str, default_voice: str) -> str:
    """Resolve a beat/sentence speaker tag ('narrator', 'quote', etc.) to a concrete TTS voice."""
    raw = (speaker or "").strip()
    if not raw or raw.lower() == "narrator":
        return default_voice
    low = raw.lower()
    if engine == "kokoro":
        if low.startswith(("af_", "am_", "bf_", "bm_")):
            return raw
        return KOKORO_SPEAKER_MAP.get(low, default_voice)
    if "-us-" in low or "neural" in low:
        return raw
    return EDGE_SPEAKER_MAP.get(low, default_voice)


def load_script_units(project_dir: Path) -> tuple[list[dict[str, Any]], dict[int, list[dict[str, Any]]]]:
    """Load spoken units and visual beats from script.json or storyboard.json."""
    script_path = project_dir / "script.json"
    storyboard_path = project_dir / "storyboard.json"
    source_path = script_path if script_path.exists() else storyboard_path
    if not source_path.exists():
        raise FileNotFoundError(f"Neither script.json nor storyboard.json found in {project_dir}")

    data = json.loads(source_path.read_text(encoding="utf-8"))
    raw_beats: list[dict[str, Any]] = list(data.get("beats") or [])
    raw_sentences: list[dict[str, Any]] = list(data.get("sentences") or [])

    if raw_sentences and raw_beats:
        beats_by_sent: dict[int, list[dict[str, Any]]] = {}
        for b in raw_beats:
            beats_by_sent.setdefault(int(b["sentence_id"]), []).append(b)
        for s in raw_sentences:
            sid = int(s["sentence_id"])
            if not s.get("speaker"):
                grp = beats_by_sent.get(sid) or []
                spk = next((g.get("speaker") for g in grp if g.get("speaker")), "narrator")
                s["speaker"] = spk
        return raw_sentences, beats_by_sent

    # Flat beat-only script.json schema: each beat is its own spoken unit (unless sharing sentence_id).
    sentences_out: list[dict[str, Any]] = []
    beats_by_sent = {}
    for idx, b in enumerate(raw_beats, start=1):
        bid = int(b.get("beat_id") or idx)
        sid = int(b.get("sentence_id") or bid)
        b["beat_id"] = bid
        b["sentence_id"] = sid
        if sid not in beats_by_sent:
            sentences_out.append({
                "sentence_id": sid,
                "act": int(b.get("act") or 1),
                "text": str(b.get("text") or ""),
                "speaker": str(b.get("speaker") or "narrator"),
            })
        beats_by_sent.setdefault(sid, []).append(b)
    return sentences_out, beats_by_sent


def synth_edge_clip(text: str, voice: str, speed: float, mp3_path: Path, wav_path: Path) -> None:
    """Synthesize a single clip using edge-tts and convert to 24 kHz mono WAV."""
    import edge_tts

    rate_pct = int(round((speed - 1.0) * 100))
    rate_str = f"{rate_pct:+d}%"

    async def _run() -> None:
        comm = edge_tts.Communicate(text, voice, rate=rate_str)
        await comm.save(str(mp3_path))

    asyncio.run(_run())
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(mp3_path), "-ar", "24000", "-ac", "1", "-c:a", "pcm_s16le", str(wav_path)],
        check=True,
        capture_output=True,
        text=True,
    )


def ensure_sentence_wav(
    audio_dir: Path,
    idx: int,
    text: str,
    engine: str,
    voice: str,
    speed: float,
    kokoro_engine: Any = None,
) -> Path:
    wav_path = audio_dir / f"sent_{idx:04d}.wav"
    if wav_path.exists() and wav_path.stat().st_size > 1024:
        return wav_path

    mp3_path = audio_dir / f"sent_{idx:04d}.mp3"
    if engine == "edge-cached" and mp3_path.exists() and mp3_path.stat().st_size > 512:
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(mp3_path), "-ar", "24000", "-ac", "1", "-c:a", "pcm_s16le", str(wav_path)],
            check=True,
            capture_output=True,
            text=True,
        )
        return wav_path

    if engine == "kokoro":
        assert kokoro_engine is not None
        samples, sr = kokoro_engine.create(text, voice=voice, speed=speed, lang="en-us")
        sf.write(str(wav_path), np.asarray(samples, dtype=np.float32), sr)
        return wav_path

    if engine in {"edge", "edge-cached"}:
        synth_edge_clip(text, voice, speed, mp3_path, wav_path)
        return wav_path

    raise RuntimeError(f"Unsupported TTS engine: {engine}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Synthesize multi-voice neural TTS, beats.json, SRT, and mixed master audio.")
    parser.add_argument("--slug", help="Project slug inside ~/youtube-channel/projects/<slug>/")
    parser.add_argument("--project-dir", type=Path, help="Override project directory")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--tts-engine", "--engine", dest="tts_engine", choices=["kokoro", "edge", "edge-cached"], default="kokoro")
    parser.add_argument("--voice", help="Default narrator voice (kokoro: am_michael/am_adam; edge: en-US-AndrewNeural)")
    parser.add_argument("--speed", type=float, default=1.03, help="Speech rate multiplier (default: 1.03)")
    parser.add_argument("--threads", type=int, default=8, help="ONNX Runtime intra_op_num_threads (default: 8)")
    parser.add_argument("--pause-sec", type=float, default=PAUSE_SEC_DEFAULT, help="Inter-sentence pause in seconds")
    return parser


REVEAL_LAYOUTS = {"big_stat", "giant_metaphor", "contrast_verdict"}
REVEAL_SFX = {"thud", "ding", "reveal", "impact", "insight"}
SUPPRESSED_TRANSITION_SFX = {"pop", "pop_in", "callout", "pop.wav"}


def compute_lead_pause_sec(
    sentence: dict[str, Any],
    sent_beats: list[dict[str, Any]],
    act: int,
    prev_act: int | None,
) -> float:
    """Return natural pause padding before chapter boundaries and major visual reveals."""
    if prev_act is not None and act != prev_act:
        return 0.65
    lead_beat = sent_beats[0] if sent_beats else {}
    layout = str(lead_beat.get("layout") or sentence.get("layout") or "").strip().lower()
    sfx = str(lead_beat.get("sfx") or sentence.get("sfx") or "").strip().lower()
    if bool(lead_beat.get("reveal") or sentence.get("reveal")) or layout in REVEAL_LAYOUTS or sfx in REVEAL_SFX:
        return 0.45
    return 0.0


def _sanitize_beat_sfx(raw_sfx: Any, part_index: int) -> str | None:
    """Keep intentional story SFX on beat entry and drop repetitive pop transition SFX."""
    if part_index > 0 or not raw_sfx:
        return None
    cleaned = str(raw_sfx).strip()
    if cleaned.lower() in SUPPRESSED_TRANSITION_SFX:
        return None
    return cleaned


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if not args.slug and not args.project_dir:
        parser.error("Provide --slug <slug> or --project-dir <path>.")

    project_dir = args.project_dir or (BASE_DIR / "projects" / args.slug)
    slug = args.slug or project_dir.name
    engine = "edge" if args.tts_engine == "edge" else args.tts_engine
    default_voice = args.voice or ("am_michael" if engine == "kokoro" else "en-US-AndrewNeural")

    sentences, beats_by_sent = load_script_units(project_dir)
    audio_dir = project_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    kokoro_engine = None
    if engine == "kokoro":
        model_path, voices_path = resolve_kokoro_paths(BASE_DIR)
        kokoro_engine = create_kokoro_engine(model_path, voices_path, threads=args.threads)
        print(f"Loaded Kokoro-ONNX ({model_path.parent.name}, intra_op_num_threads={args.threads}, default={default_voice})", flush=True)

    sample_rate = 24000
    sent_clips: list[np.ndarray] = []
    sent_durations: list[float] = []
    sent_voices: list[str] = []

    for idx, s in enumerate(sentences, start=1):
        voice = resolve_voice_for_speaker(s.get("speaker"), "kokoro" if engine == "kokoro" else "edge", default_voice)
        wav_path = ensure_sentence_wav(
            audio_dir=audio_dir,
            idx=idx,
            text=str(s["text"]),
            engine=engine,
            voice=voice,
            speed=args.speed,
            kokoro_engine=kokoro_engine,
        )
        samples, sr = sf.read(str(wav_path), dtype="float32")
        if samples.ndim > 1:
            samples = samples.mean(axis=1)
        sample_rate = sr
        dur = len(samples) / float(sr)
        sent_clips.append(samples)
        sent_durations.append(dur)
        sent_voices.append(voice)
        if idx % 20 == 0 or idx == len(sentences):
            print(f"TTS synthesized {idx}/{len(sentences)} clips (cumul speech: {sum(sent_durations):.1f}s)", flush=True)

    pause_samples = np.zeros(int(round(args.pause_sec * sample_rate)), dtype=np.float32)
    combined_parts: list[np.ndarray] = []
    srt_lines: list[str] = []
    final_beats: list[dict[str, Any]] = []
    act_starts: dict[int, float] = {}

    cur_t = 0.0
    prev_act: int | None = None
    for idx, (s, clip, dur, used_voice) in enumerate(zip(sentences, sent_clips, sent_durations, sent_voices), start=1):
        act = int(s.get("act") or 1)
        s_beats = beats_by_sent[int(s["sentence_id"])]

        lead_pause = compute_lead_pause_sec(s, s_beats, act=act, prev_act=prev_act) if idx > 1 else 0.0
        if lead_pause > 0.0:
            lead_samples = np.zeros(int(round(lead_pause * sample_rate)), dtype=np.float32)
            combined_parts.append(lead_samples)
            if final_beats:
                final_beats[-1]["duration_sec"] = round(float(final_beats[-1]["duration_sec"]) + lead_pause, 4)
            cur_t += lead_pause

        if act not in act_starts:
            act_starts[act] = cur_t

        start_t = cur_t
        end_t = start_t + dur
        srt_lines.append(f"{idx}\n{fmt_srt_ts(start_t)} --> {fmt_srt_ts(end_t)}\n{s['text']}\n")

        span_dur = dur + (args.pause_sec if idx < len(sentences) else 0.0)
        n_parts = len(s_beats)
        part_dur = span_dur / n_parts

        for p_i, b in enumerate(s_beats):
            b_start = start_t + p_i * part_dur
            b_dur = part_dur if p_i < n_parts - 1 else (start_t + span_dur - b_start)
            final_beats.append({
                "beat_id": b["beat_id"],
                "sentence_id": s["sentence_id"],
                "start_sec": round(b_start, 4),
                "duration_sec": round(b_dur, 4),
                "act": act,
                "speaker": b.get("speaker") or s.get("speaker") or "narrator",
                "voice": used_voice,
                "text": b.get("text") or s["text"],
                "stage": b.get("stage", "stage_white_grey"),
                "pose": b.get("pose", "neutral"),
                "action": b.get("action"),
                "layout": b.get("layout"),
                "framing": b.get("framing", "left"),
                "prop_type": b.get("prop_type", "card"),
                "label": b.get("label", ""),
                "scene_svg": b.get("scene_svg", f"scenes/beat_{int(b['beat_id']):04d}_f1.svg"),
                "sfx": _sanitize_beat_sfx(b.get("sfx"), p_i),
            })

        combined_parts.append(clip)
        if idx < len(sentences):
            combined_parts.append(pause_samples)
        cur_t += span_dur
        prev_act = act

    narration_arr = np.concatenate(combined_parts)
    narration_path = project_dir / "narration.wav"
    sf.write(str(narration_path), narration_arr, sample_rate)

    beats_payload = {
        "slug": slug,
        "channel": "The Curiosity Catalogue",
        "tts_engine": engine,
        "total_duration_sec": round(cur_t, 3),
        "act_starts_sec": {str(k): round(v, 2) for k, v in act_starts.items()},
        "beats": final_beats,
    }
    (project_dir / "beats.json").write_text(json.dumps(beats_payload, indent=2) + "\n", encoding="utf-8")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    srt_path = args.output_dir / f"{slug}_captions.srt"
    srt_path.write_text("\n".join(srt_lines), encoding="utf-8")

    master_wav = project_dir / "master_audio.wav"
    subprocess.run([
        sys.executable,
        str(BASE_DIR / "scripts/audio_mix.py"),
        "--narration", str(narration_path),
        "--beats", str(project_dir / "beats.json"),
        "--out", str(master_wav),
    ], check=True)

    # Mirror master audio into audio/master.wav so both paths stay in sync.
    audio_master = audio_dir / "master.wav"
    if audio_master.exists():
        audio_master.unlink()
    try:
        os.link(master_wav, audio_master)
    except OSError:
        shutil.copyfile(master_wav, audio_master)

    print("Audio Summary:")
    print(f"  Engine: {engine} (default voice: {default_voice})")
    print(f"  Total duration: {cur_t:.2f}s ({cur_t/60:.2f} min)")
    print("  Act starts: " + ", ".join(f"Act {k}={fmt_mmss(v)}" for k, v in sorted(act_starts.items())))
    print(f"  Captions SRT: {srt_path}")
    print(f"  Master audio: {master_wav} (linked at {audio_master})")


if __name__ == "__main__":
    main()
