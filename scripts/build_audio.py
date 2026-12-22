#!/usr/bin/env python3
"""Multi-voice neural TTS synthesis (Kokoro-ONNX / Edge-TTS), timecoded beats.json, SRT, and master audio mixer."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = BASE_DIR / "output"
DEFAULT_SFX_DIR = BASE_DIR / "assets/sfx"
PAUSE_SEC_DEFAULT = 0.28
DEFAULT_SPEECH_SPEED = 1.0
DEFAULT_PAUSE_BEAT_SEC = 0.38
KNOWN_NONVERBAL_CUES = {"sigh", "inhale", "chuckle", "pause_beat", "pause"}
INLINE_CUE_PATTERN = re.compile(
    r"\[\s*(sigh|inhale|chuckle|pause_beat|pause)\s*\]",
    flags=re.IGNORECASE,
)


ORPHEUS_EMOTION_TAGS = ("chuckle", "sigh", "gasp", "laugh", "groan")
ORPHEUS_EMOTION_TAG_PATTERN = re.compile(
    r"<\s*(?:chuckle|sigh|gasp|laugh|groan)\s*>",
    flags=re.IGNORECASE,
)


def strip_emotion_tags(text: str) -> str:
    """Remove inline Orpheus emotion tags (<chuckle>, <sigh>, <gasp>, <laugh>, <groan>) cleanly."""
    cleaned = ORPHEUS_EMOTION_TAG_PATTERN.sub(" ", str(text or ""))
    cleaned = re.sub(r"\s+", " ", cleaned)
    return re.sub(r"\s+([,.!?;:])", r"\1", cleaned).strip()


def extract_inline_cues(text: str) -> tuple[str, list[str]]:
    """Strip inline bracketed non-verbal cues and Orpheus emotion tags before Kokoro TTS / captions."""
    found: list[str] = []

    def _collect(match: re.Match[str]) -> str:
        cue = match.group(1).strip().lower()
        if cue == "pause":
            cue = "pause_beat"
        found.append(cue)
        return " "

    cleaned = INLINE_CUE_PATTERN.sub(_collect, text)
    cleaned = strip_emotion_tags(cleaned)
    return cleaned, found


def load_sfx_manifest(sfx_dir: Path = DEFAULT_SFX_DIR) -> dict[str, Any]:
    """Load assets/sfx/manifest.json safely, returning an empty structure if absent."""
    manifest_path = sfx_dir / "manifest.json"
    if not manifest_path.exists():
        return {"defaults": {}, "cues": {}}
    try:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            return raw
    except (OSError, json.JSONDecodeError) as exc:
        print(f"Warning: could not parse {manifest_path}: {exc}", file=sys.stderr, flush=True)
    return {"defaults": {}, "cues": {}}


AUTO_HOOK_SPEED = 1.05
AUTO_REVEAL_SPEED = 0.95
REVEAL_PHRASES = ("here's why", "the truth is", "turns out")
AUTO_SFX_CUE_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("sigh", re.compile(r"\b(?:exhausted|tired|burnout|burnt\s+out|drained)\b", flags=re.IGNORECASE)),
    ("chuckle", re.compile(r"\b(?:funny\s+enough|ironically|hilarious)\b", flags=re.IGNORECASE)),
    ("pause_beat", re.compile(r"(?:\bwait\s*(?:—|--|-)|\bhere['’]s\s+the\s+catch\b|\bpause\b)", flags=re.IGNORECASE)),
)


def infer_auto_speed(
    text: str,
    beat_position: int | None = None,
    default_speed: float = DEFAULT_SPEECH_SPEED,
) -> float:
    """Rule-based speed tagging when speed is omitted: 1.05 hooks, 0.95 reveals/questions, else default."""
    if beat_position is not None and 1 <= beat_position <= 2:
        return AUTO_HOOK_SPEED
    normalized = text.strip().replace("\u2019", "'").lower()
    if normalized.endswith("?") or any(phrase in normalized for phrase in REVEAL_PHRASES):
        return AUTO_REVEAL_SPEED
    return float(default_speed)


def infer_auto_sfx_cue(text: str) -> str | None:
    """Rule-based non-verbal cue tagging when sfx_cue is omitted."""
    normalized = text.strip()
    if not normalized:
        return None
    for cue_name, pattern in AUTO_SFX_CUE_RULES:
        if pattern.search(normalized):
            return cue_name
    return None


def resolve_beat_speed(
    sentence: dict[str, Any],
    sent_beats: list[dict[str, Any]],
    default_speed: float = DEFAULT_SPEECH_SPEED,
    *,
    beat_position: int | None = None,
    clean_text: str | None = None,
) -> float:
    """Resolve optional per-beat speed override (clamped to [0.75, 1.35]), or auto-tag by rule."""
    lead_beat = sent_beats[0] if sent_beats else {}
    raw = lead_beat.get("speed")
    if raw is None:
        raw = sentence.get("speed")
    if raw is None or str(raw).strip() == "":
        pos = beat_position
        if pos is None and lead_beat.get("beat_id") is not None:
            try:
                pos = int(lead_beat["beat_id"])
            except (TypeError, ValueError):
                pos = None
        text_for_rule = clean_text if clean_text is not None else str(lead_beat.get("text") or sentence.get("text") or "")
        return infer_auto_speed(text_for_rule, beat_position=pos, default_speed=default_speed)
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return float(default_speed)
    return round(max(0.75, min(1.35, val)), 3)


def _normalize_cue_name(raw_cue: Any) -> str | None:
    if raw_cue is None:
        return None
    cue = str(raw_cue).strip().lower().strip("[]")
    if not cue or cue == "none" or cue == "null":
        return None
    if cue == "pause":
        return "pause_beat"
    return cue


def resolve_unit_sfx_cues(
    sentence: dict[str, Any],
    sent_beats: list[dict[str, Any]],
    inline_cues: list[str],
    *,
    clean_text: str | None = None,
) -> list[tuple[str, str]]:
    """Collect (cue_name, source) from inline markers, explicit sfx_cue, or rule-based auto-tagging."""
    collected: list[tuple[str, str]] = []
    seen: set[str] = set()

    for cue in inline_cues:
        norm = _normalize_cue_name(cue)
        if norm and norm not in seen:
            collected.append((norm, "inline"))
            seen.add(norm)

    lead_beat = sent_beats[0] if sent_beats else {}
    explicit_values = (lead_beat.get("sfx_cue"), sentence.get("sfx_cue"))
    explicitly_set = any(v is not None and str(v).strip() != "" for v in explicit_values)

    for candidate in explicit_values:
        norm = _normalize_cue_name(candidate)
        if norm and norm not in seen:
            collected.append((norm, "sfx_cue"))
            seen.add(norm)

    if not collected and not explicitly_set:
        text_for_rule = clean_text if clean_text is not None else str(lead_beat.get("text") or sentence.get("text") or "")
        auto_cue = infer_auto_sfx_cue(text_for_rule)
        if auto_cue:
            collected.append((auto_cue, "auto"))

    return collected


def build_audio_cues_payload(
    slug: str,
    cues: list[dict[str, Any]],
    default_speed: float = DEFAULT_SPEECH_SPEED,
    sfx_dir: Path = DEFAULT_SFX_DIR,
) -> dict[str, Any]:
    """Build serializable audio_cues.json payload with millisecond timestamps."""
    manifest_path = sfx_dir / "manifest.json"
    return {
        "slug": slug,
        "default_speed": default_speed,
        "manifest_path": str(manifest_path),
        "cue_count": len(cues),
        "cues": cues,
    }

# Single consistent narrator voice locked across narration, scientific explanations, and inner quotes.
# Secondary voice is reserved ONLY for explicitly tagged dialogue quotes.
KOKORO_SPEAKER_MAP = {
    "narrator": "af_heart",
    "michael": "af_heart",
    "adam": "af_heart",
    "quote": "af_heart",
    "female": "af_heart",
    "heart": "af_heart",
    "quote_male": "af_heart",
    "researcher": "af_heart",
    "study": "af_heart",
    "expert": "af_heart",
    "fenrir": "af_heart",
    "stickman": "af_heart",
    "character": "af_heart",
    "dialogue": "af_bella",
    "dialogue_quote": "af_bella",
}

EDGE_SPEAKER_MAP = {
    "narrator": "en-US-AndrewNeural",
    "quote": "en-US-AndrewNeural",
    "female": "en-US-AndrewNeural",
    "quote_male": "en-US-AndrewNeural",
    "researcher": "en-US-AndrewNeural",
    "study": "en-US-AndrewNeural",
    "expert": "en-US-AndrewNeural",
    "stickman": "en-US-AndrewNeural",
    "character": "en-US-AndrewNeural",
    "dialogue": "en-US-GuyNeural",
    "dialogue_quote": "en-US-GuyNeural",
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
        clean_text, _ = extract_inline_cues(text)
        samples, sr = kokoro_engine.create(clean_text, voice=voice, speed=speed, lang="en-us")
        sf.write(str(wav_path), np.asarray(samples, dtype=np.float32), sr)
        return wav_path

    if engine in {"edge", "edge-cached"}:
        clean_text, _ = extract_inline_cues(text)
        synth_edge_clip(clean_text, voice, speed, mp3_path, wav_path)
        return wav_path

    raise RuntimeError(f"Unsupported TTS engine: {engine}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Synthesize multi-voice neural TTS, beats.json, SRT, and mixed master audio.")
    parser.add_argument("--slug", help="Project slug inside ~/youtube-channel/projects/<slug>/")
    parser.add_argument("--project-dir", type=Path, help="Override project directory")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--tts-engine", "--engine", dest="tts_engine", choices=["kokoro", "edge", "edge-cached"], default="kokoro")
    parser.add_argument("--voice", help="Default narrator voice (kokoro: af_heart/af_bella/am_michael; edge: en-US-AndrewNeural)")
    parser.add_argument("--speed", type=float, default=DEFAULT_SPEECH_SPEED, help="Default speech rate multiplier (default: 1.0)")
    parser.add_argument("--threads", type=int, default=8, help="ONNX Runtime intra_op_num_threads (default: 8)")
    parser.add_argument("--pause-sec", type=float, default=PAUSE_SEC_DEFAULT, help="Inter-sentence pause in seconds")
    parser.add_argument("--sfx-dir", type=Path, default=DEFAULT_SFX_DIR, help="Directory holding SFX clips and manifest.json")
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
    default_voice = args.voice or ("af_heart" if engine == "kokoro" else "en-US-AndrewNeural")

    sentences, beats_by_sent = load_script_units(project_dir)
    manifest = load_sfx_manifest(args.sfx_dir)
    pause_beat_sec = float(
        ((manifest.get("cues") or {}).get("pause_beat") or {}).get("pause_ms", DEFAULT_PAUSE_BEAT_SEC * 1000)
    ) / 1000.0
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
    sent_clean_texts: list[str] = []
    sent_speeds: list[float] = []
    sent_cues: list[list[tuple[str, str]]] = []

    for idx, s in enumerate(sentences, start=1):
        s_beats = beats_by_sent[int(s["sentence_id"])]
        clean_text, inline_cues = extract_inline_cues(str(s["text"]))
        beat_pos = int(s_beats[0]["beat_id"]) if (s_beats and s_beats[0].get("beat_id") is not None) else idx
        unit_speed = resolve_beat_speed(
            s, s_beats, default_speed=args.speed, beat_position=beat_pos, clean_text=clean_text
        )
        unit_cues = resolve_unit_sfx_cues(s, s_beats, inline_cues, clean_text=clean_text)
        voice = resolve_voice_for_speaker(s.get("speaker"), "kokoro" if engine == "kokoro" else "edge", default_voice)
        wav_path = ensure_sentence_wav(
            audio_dir=audio_dir,
            idx=idx,
            text=clean_text,
            engine=engine,
            voice=voice,
            speed=unit_speed,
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
        sent_clean_texts.append(clean_text)
        sent_speeds.append(unit_speed)
        sent_cues.append(unit_cues)
        if idx % 20 == 0 or idx == len(sentences):
            print(f"TTS synthesized {idx}/{len(sentences)} clips (cumul speech: {sum(sent_durations):.1f}s)", flush=True)

    pause_samples = np.zeros(int(round(args.pause_sec * sample_rate)), dtype=np.float32)
    combined_parts: list[np.ndarray] = []
    srt_lines: list[str] = []
    final_beats: list[dict[str, Any]] = []
    audio_cue_events: list[dict[str, Any]] = []
    act_starts: dict[int, float] = {}

    cur_t = 0.0
    prev_act: int | None = None
    for idx, (s, clip, dur, used_voice, clean_text, used_speed, unit_cues) in enumerate(
        zip(sentences, sent_clips, sent_durations, sent_voices, sent_clean_texts, sent_speeds, sent_cues),
        start=1,
    ):
        act = int(s.get("act") or 1)
        s_beats = beats_by_sent[int(s["sentence_id"])]

        lead_pause = compute_lead_pause_sec(s, s_beats, act=act, prev_act=prev_act) if idx > 1 else 0.0
        has_pause_beat = any(c == "pause_beat" for c, _ in unit_cues)
        if has_pause_beat:
            lead_pause = max(lead_pause, pause_beat_sec)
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
        srt_lines.append(f"{idx}\n{fmt_srt_ts(start_t)} --> {fmt_srt_ts(end_t)}\n{clean_text}\n")

        # Record millisecond timestamps for non-verbal cues at the natural pause point entering this unit.
        first_beat_id = int(s_beats[0]["beat_id"]) if s_beats else idx
        cue_time_sec = max(0.0, start_t - (min(0.12, lead_pause * 0.5) if lead_pause > 0.0 else 0.0))
        for cue_name, cue_source in unit_cues:
            audio_cue_events.append({
                "cue": cue_name,
                "beat_id": first_beat_id,
                "sentence_id": int(s["sentence_id"]),
                "timestamp_ms": int(round(cue_time_sec * 1000)),
                "time_sec": round(cue_time_sec, 3),
                "source": cue_source,
            })

        span_dur = dur + (args.pause_sec if idx < len(sentences) else 0.0)
        n_parts = len(s_beats)
        part_dur = span_dur / n_parts

        for p_i, b in enumerate(s_beats):
            b_start = start_t + p_i * part_dur
            b_dur = part_dur if p_i < n_parts - 1 else (start_t + span_dur - b_start)
            beat_clean_text, _ = extract_inline_cues(str(b.get("text") or clean_text))
            primary_cue = unit_cues[0][0] if (p_i == 0 and unit_cues) else None
            beat_entry: dict[str, Any] = {
                "beat_id": b["beat_id"],
                "sentence_id": s["sentence_id"],
                "start_sec": round(b_start, 4),
                "duration_sec": round(b_dur, 4),
                "act": act,
                "speaker": b.get("speaker") or s.get("speaker") or "narrator",
                "voice": used_voice,
                "speed": used_speed,
                "text": beat_clean_text or clean_text,
                "stage": b.get("stage", "stage_white_grey"),
                "pose": b.get("pose", "neutral"),
                "action": b.get("action"),
                "layout": b.get("layout"),
                "framing": b.get("framing", "left"),
                "prop_type": b.get("prop_type", "card"),
                "label": b.get("label", ""),
                "scene_svg": b.get("scene_svg", f"scenes/beat_{int(b['beat_id']):04d}_f1.svg"),
                "sfx": _sanitize_beat_sfx(b.get("sfx"), p_i),
            }
            if primary_cue:
                beat_entry["sfx_cue"] = primary_cue
            final_beats.append(beat_entry)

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
        "default_speed": args.speed,
        "total_duration_sec": round(cur_t, 3),
        "act_starts_sec": {str(k): round(v, 2) for k, v in act_starts.items()},
        "beats": final_beats,
    }
    (project_dir / "beats.json").write_text(json.dumps(beats_payload, indent=2) + "\n", encoding="utf-8")

    audio_cues_path = project_dir / "audio_cues.json"
    audio_cues_payload = build_audio_cues_payload(slug, audio_cue_events, default_speed=args.speed, sfx_dir=args.sfx_dir)
    audio_cues_path.write_text(json.dumps(audio_cues_payload, indent=2) + "\n", encoding="utf-8")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    srt_path = args.output_dir / f"{slug}_captions.srt"
    srt_path.write_text("\n".join(srt_lines), encoding="utf-8")

    master_wav = project_dir / "master_audio.wav"
    subprocess.run([
        sys.executable,
        str(BASE_DIR / "scripts/audio_mix.py"),
        "--narration", str(narration_path),
        "--beats", str(project_dir / "beats.json"),
        "--audio-cues", str(audio_cues_path),
        "--sfx-dir", str(args.sfx_dir),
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
    print(f"  Audio cues: {audio_cues_path} ({len(audio_cue_events)} cue(s))")
    print(f"  Master audio: {master_wav} (linked at {audio_master})")


if __name__ == "__main__":
    main()
