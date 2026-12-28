#!/usr/bin/env python3
"""100% CPU Playwright + Live JS SVG 20fps Ink Explainer Render Worker.

Zero GPU, zero AI image APIs, $0 cost on Kaggle CPU:
1. Installs chatterbox-tts (--no-deps safe mode) + playwright (Chromium) on CPU.
2. Deduplicates/splits shared-sentence beats so narration never loops.
3. Synthesizes expressive narration with Chatterbox-Turbo on CPU + FFmpeg mastering.
4. Drives a true 20fps live-animated Ink Explainer (@Inkexplainer96) SVG engine in
   headless Chromium (Playwright) piped straight into FFmpeg (parallelized across CPUs):
   - Blinking & darting eyes, breathing, waving, clutching head, shivering, subtle head shading
   - Dynamic camera cuts, smooth ease-in/out zooms & pans, spring-bounce pop-ins (back())
   - Hand-inked white paper label boxes, live-drawing arrows (stroke-dasharray), 10 animated sets
   - Procedural numpy pop SFX synced to every animation pop-in + clean captions
5. Fires GitHub repository_dispatch `kaggle_render_complete` for `finish_upload.yml`.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import multiprocessing
import os
import re
import subprocess
import sys
import urllib.request
import wave
from pathlib import Path
from typing import Any

FPS = 30
VIEW_W = 960
VIEW_H = 540
SAMPLE_RATE = 24000

_PROGRESS_TOPIC = ""
_PROGRESS_DRY_RUN = False

_TAG_MAP = {
    "chuckle": "[chuckle]",
    "laugh": "[laugh]",
    "sigh": "[sigh]",
    "gasp": "[gasp]",
    "cough": "[cough]",
    "groan": "[sigh]",
    "clear throat": "[clear throat]",
    "sniff": "[sniff]",
    "shush": "[shush]",
}
_ANGLE_TAG_RE = re.compile(
    r"<\s*(chuckle|laugh|sigh|gasp|cough|groan|clear throat|sniff|shush)\s*>",
    flags=re.IGNORECASE,
)


def set_progress_context(*, topic: str | None = None, dry_run: bool = False) -> None:
    global _PROGRESS_TOPIC, _PROGRESS_DRY_RUN
    _PROGRESS_TOPIC = str(topic or "").strip()
    _PROGRESS_DRY_RUN = bool(dry_run)


def report_progress(message: str, *, dry_run: bool | None = None) -> None:
    print(f"[PROGRESS] {message}", flush=True)
    is_dry = _PROGRESS_DRY_RUN if dry_run is None else dry_run
    topic = _PROGRESS_TOPIC or str(os.environ.get("NTFY_TOPIC") or "").strip()
    if is_dry or not topic:
        return
    try:
        req = urllib.request.Request(
            f"https://ntfy.sh/{topic}",
            data=message.encode("utf-8"),
            method="POST",
            headers={"Title": "Curiosity CPU Worker"},
        )
        with urllib.request.urlopen(req, timeout=8):
            pass
    except Exception:
        pass


def resolve_secret(name: str, meta: dict[str, Any] | None = None) -> str:
    val = str(os.environ.get(name) or "").strip()
    if val:
        return val
    if meta:
        for k in (name, name.lower()):
            v = str(meta.get(k) or "").strip()
            if v:
                return v
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore[import-not-found]
        v = str(UserSecretsClient().get_secret(name) or "").strip()
        if v:
            return v
    except Exception:
        pass
    return ""


def ensure_cpu_deps(*, dry_run: bool = False) -> None:
    """Install chatterbox-tts (--no-deps) and Playwright Chromium on Kaggle CPU."""
    if dry_run or str(os.environ.get("SKIP_ENSURE_DEPS", "")).strip() == "1":
        return
    need_chatterbox = importlib.util.find_spec("chatterbox") is None
    need_playwright = importlib.util.find_spec("playwright") is None

    if need_playwright:
        report_progress("Startup: installing Playwright + Chromium (CPU 20fps vector engine)")
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "--prefer-binary", "playwright", "numpy"],
            check=True,
        )
        subprocess.run([sys.executable, "-m", "playwright", "install", "--with-deps", "chromium"], check=True)

    if need_chatterbox:
        report_progress("Startup: installing chatterbox-tts (CPU safe mode)")
        subprocess.run(
            [
                sys.executable, "-m", "pip", "install", "-q",
                "--no-deps", "--prefer-binary",
                "chatterbox-tts",
            ],
            check=True,
        )
        sub_deps = [
            "conformer", "s3tokenizer", "resemble-perth", "pyloudnorm",
            "omegaconf", "antlr4-python3-runtime==4.9.3", "onnx", "onnxruntime",
            "diffusers", "safetensors", "einops", "librosa", "soundfile",
        ]
        for pkg in sub_deps:
            mod_name = pkg.split("==")[0].replace("-", "_")
            if mod_name == "resemble_perth":
                mod_name = "perth"
            elif mod_name == "antlr4_python3_runtime":
                mod_name = "antlr4"
            if importlib.util.find_spec(mod_name) is None:
                subprocess.run(
                    [sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--prefer-binary", pkg],
                    check=False,
                )


def _split_text_evenly(text: str, parts: int) -> list[str]:
    words = text.split()
    if parts <= 1 or len(words) < parts * 2:
        return [text] + [""] * (parts - 1)
    chunks: list[str] = []
    start = 0
    for i in range(parts):
        if i == parts - 1:
            chunks.append(" ".join(words[start:]))
            break
        target = start + max(2, (len(words) - start) // (parts - i))
        best = target
        for off in range(0, 4):
            for cand in (target + off, target - off):
                if start + 2 <= cand < len(words) - 1:
                    if words[cand - 1].endswith((",", ";", ":", "—", "-")):
                        best = cand
                        break
            if best != target:
                break
        chunks.append(" ".join(words[start:best]))
        start = best
    return chunks


def load_scenes_plan(input_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    for name in ("scenes.json", "scenes_prompts.json"):
        candidate = input_dir / name
        if candidate.exists():
            raw = json.loads(candidate.read_text(encoding="utf-8"))
            scenes = list(raw.get("scenes", raw) if isinstance(raw, dict) else raw)
            script_path = input_dir / "script.json"
            beat_text_by_id: dict[int, str] = {}
            sent_text_by_id: dict[int, str] = {}
            if script_path.exists():
                script_raw = json.loads(script_path.read_text(encoding="utf-8"))
                for s in script_raw.get("sentences") or []:
                    if s.get("sentence_id") is not None:
                        sent_text_by_id[int(s["sentence_id"])] = str(s.get("text") or "").strip()
                for b in script_raw.get("beats") or []:
                    bid = b.get("beat_id")
                    if bid is not None:
                        txt = str(b.get("text") or "").strip()
                        if not txt and b.get("sentence_id") is not None:
                            txt = sent_text_by_id.get(int(b["sentence_id"]), "")
                        beat_text_by_id[int(bid)] = txt

            for idx, sc in enumerate(scenes, start=1):
                if not str(sc.get("narration_text") or sc.get("text") or "").strip():
                    bid = sc.get("beat_id") or sc.get("scene_id") or idx
                    if bid is not None and beat_text_by_id.get(int(bid)):
                        sc["narration_text"] = beat_text_by_id[int(bid)]

            # Deduplicate consecutive identical sentences (fixes 17s loop bug when 2 beats share 1 sentence)
            i = 0
            while i < len(scenes):
                base_txt = str(scenes[i].get("narration_text") or scenes[i].get("text") or "").strip()
                j = i + 1
                while j < len(scenes):
                    nxt_txt = str(scenes[j].get("narration_text") or scenes[j].get("text") or "").strip()
                    if base_txt and nxt_txt.lower() == base_txt.lower():
                        j += 1
                    else:
                        break
                run_len = j - i
                if run_len > 1 and base_txt:
                    split_parts = _split_text_evenly(base_txt, run_len)
                    for k in range(run_len):
                        scenes[i + k]["narration_text"] = split_parts[k]
                i = j

            meta = raw if isinstance(raw, dict) else {"scenes": scenes}
            return meta, scenes
    raise FileNotFoundError(f"Neither scenes.json nor scenes_prompts.json found in {input_dir}")


def load_job_meta(input_dir: Path) -> dict[str, Any]:
    job_path = input_dir / "job.json"
    if job_path.exists():
        try:
            return json.loads(job_path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


def normalize_chatterbox_text(text: str) -> str:
    s = str(text or "").strip()
    s = _ANGLE_TAG_RE.sub(lambda m: _TAG_MAP.get(m.group(1).lower(), ""), s)
    return re.sub(r"\s+", " ", s).strip()


def strip_emotion_tags_for_captions(text: str) -> str:
    s = _ANGLE_TAG_RE.sub("", str(text or ""))
    s = re.sub(r"\[(?:chuckle|laugh|sigh|gasp|cough|clear throat|sniff|shush)\]", "", s, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", s).strip()


def _write_silence_wav(path: Path, duration_sec: float, sample_rate: int = SAMPLE_RATE) -> None:
    n_frames = max(1, int(round(duration_sec * sample_rate)))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * n_frames)


def _get_wav_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as wf:
        return wf.getnframes() / float(wf.getframerate() or SAMPLE_RATE)


def _synthesize_audio_qwen3_cpu(
    scenes: list[dict[str, Any]],
    out_wav: Path,
    *,
    input_dir: Path,
    timings_out: Path,
) -> Path:
    """Pure-C Qwen3-TTS production TTS (integrated from curiosity-catalogue-v2).

    Used only when TTS_ENGINE=qwen3_tts (see voice_prosody.get_tts_engine).
    Any failure -- missing binary, CLI error, short output -- falls back
    cleanly to the hardened Chatterbox-Turbo path for the whole file, so
    enabling the new engine can never make a render worse than today.
    """
    import shutil as _shutil
    import sys as _sys

    _kw_dir = str(Path(__file__).resolve().parent)
    if _kw_dir not in _sys.path:
        _sys.path.append(_kw_dir)
    import voice_prosody as vp  # type: ignore

    if not (os.environ.get("QWEN3_TTS_BIN", "").strip() or _shutil.which("qwen3-tts")):
        print("[TTS] TTS_ENGINE=qwen3_tts but no qwen3-tts binary found; falling back to Chatterbox", flush=True)
        return synthesize_audio_chatterbox_cpu(
            scenes, out_wav, input_dir=input_dir, timings_out=timings_out, _force_chatterbox=True
        )

    report_progress("TTS: Qwen3-TTS (pure-C CPU) selected; Chatterbox remains fallback")
    seg_dir = out_wav.parent / "tts_segments_qwen3"
    seg_dir.mkdir(parents=True, exist_ok=True)
    timings: list[dict[str, Any]] = []
    concat_files: list[Path] = []
    cursor = 0.0
    sr = SAMPLE_RATE

    for idx, sc in enumerate(scenes, start=1):
        sid = int(sc.get("scene_id") or sc.get("beat_id") or idx)
        raw_text = str(sc.get("narration_text") or sc.get("text") or "").strip()
        clean_text = strip_emotion_tags_for_captions(raw_text)
        tts_text = vp.shape_conversational_text(clean_text)
        seg_wav = seg_dir / f"line_{sid:03d}.wav"

        if not tts_text:
            _write_silence_wav(seg_wav, 2.2, sample_rate=sr)
        else:
            _prosody_cfg, pause_sec = vp.infer_beat_prosody(clean_text, idx, len(scenes))
            emotion = ""
            _low = raw_text.lower()
            for _tag in ("joy", "sad", "sigh"):
                if f"[{_tag}]" in _low or f"<{_tag}>" in _low:
                    emotion = _tag
                    break
            result = vp.synthesize_qwen3_tts(tts_text, seg_wav, emotion=emotion)
            if result is None:
                print(f"[TTS] Qwen3-TTS failed on line {sid}; falling back whole file to Chatterbox", flush=True)
                return synthesize_audio_chatterbox_cpu(
                    scenes, out_wav, input_dir=input_dir, timings_out=timings_out, _force_chatterbox=True
                )
            if pause_sec > 0:
                try:
                    with wave.open(str(seg_wav), "rb") as _wf:
                        _params = _wf.getparams()
                        _frames = _wf.readframes(_wf.getnframes())
                    with wave.open(str(seg_wav), "wb") as _wf:
                        _wf.setparams(_params)
                        _wf.writeframes(_frames + b"\x00" * (_params.sampwidth * _params.nchannels * int(sr * pause_sec)))
                except Exception:
                    pass

        dur = max(1.4, _get_wav_duration(seg_wav))
        sc["duration_sec"] = round(dur, 3)
        timings.append({
            "scene_id": sid,
            "text": clean_text,
            "start_sec": round(cursor, 3),
            "end_sec": round(cursor + dur, 3),
            "duration_sec": round(dur, 3),
        })
        cursor += dur
        concat_files.append(seg_wav)
        if idx == 1 or idx % 5 == 0 or idx == len(scenes):
            report_progress(f"TTS: Qwen3-TTS synthesized {idx}/{len(scenes)} lines ({cursor:.1f}s total)")

    concat_list = seg_dir / "concat.txt"
    concat_list.write_text("\n".join(f"file '{p.resolve().as_posix()}'" for p in concat_files) + "\n", encoding="utf-8")
    raw_master = out_wav.parent / "raw_narration.wav"
    subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_list), "-c:a", "pcm_s16le", "-ar", str(SAMPLE_RATE), "-ac", "1", str(raw_master)],
        check=True,
    )
    vp.apply_warm_commercial_master(raw_master, out_wav, sample_rate=SAMPLE_RATE)
    timings_out.write_text(json.dumps(timings, indent=2), encoding="utf-8")
    return out_wav


def synthesize_audio_chatterbox_cpu(
    scenes: list[dict[str, Any]],
    out_wav: Path,
    *,
    input_dir: Path,
    timings_out: Path,
    dry_run: bool = False,
    _force_chatterbox: bool = False,
) -> Path:
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    if dry_run:
        timings = []
        cursor = 0.0
        for idx, sc in enumerate(scenes, start=1):
            sid = int(sc.get("scene_id") or sc.get("beat_id") or idx)
            txt = strip_emotion_tags_for_captions(sc.get("narration_text") or sc.get("text") or f"Scene {sid}")
            dur = max(2.6, len(txt.split()) * 0.34)
            sc["duration_sec"] = round(dur, 3)
            timings.append({
                "scene_id": sid,
                "text": txt,
                "start_sec": round(cursor, 3),
                "end_sec": round(cursor + dur, 3),
                "duration_sec": round(dur, 3),
            })
            cursor += dur
        timings_out.write_text(json.dumps(timings, indent=2), encoding="utf-8")
        return out_wav

    if not _force_chatterbox:
        import sys as _sys_engine

        _kw_dir_engine = str(Path(__file__).resolve().parent)
        if _kw_dir_engine not in _sys_engine.path:
            _sys_engine.path.append(_kw_dir_engine)
        try:
            import voice_prosody as _vp_engine  # type: ignore

            _use_qwen = _vp_engine.get_tts_engine() == "qwen3_tts"
        except Exception:
            _use_qwen = False
        if _use_qwen:
            report_progress("TTS: TTS_ENGINE=qwen3_tts - attempting pure-C Qwen3-TTS with Chatterbox fallback")
            return _synthesize_audio_qwen3_cpu(scenes, out_wav, input_dir=input_dir, timings_out=timings_out)

    import torch
    import torchaudio

    try:
        from chatterbox.tts_turbo import ChatterboxTurboTTS  # type: ignore
        report_progress("TTS: loading Chatterbox-Turbo on CPU")
        model = ChatterboxTurboTTS.from_pretrained(device="cpu")
    except Exception as exc:
        print(f"[TTS] ChatterboxTurboTTS fallback ({exc}); loading ChatterboxTTS", flush=True)
        from chatterbox.tts import ChatterboxTTS  # type: ignore
        model = ChatterboxTTS.from_pretrained(device="cpu")

    voice_ref = None
    for cand in (
        input_dir / "assets" / "voice_ref.wav",
        input_dir / "voice_ref.wav",
        Path(__file__).resolve().parent.parent / "assets" / "voice_ref.wav",
    ):
        if cand.exists() and cand.stat().st_size > 1024:
            voice_ref = str(cand)
            break

    import sys as _sys
    _kw_dir = str(Path(__file__).resolve().parent)
    if _kw_dir not in _sys.path:
        _sys.path.append(_kw_dir)
    import voice_prosody as vp  # type: ignore

    # Fix Double vs Float crash in ChatterboxTurboTTS s3tokenizer and pre-compute voice conditionals once
    prepared_conds = vp.prepare_chatterbox_voice_ref_float32(model, voice_ref)

    seg_dir = out_wav.parent / "tts_segments"
    seg_dir.mkdir(parents=True, exist_ok=True)
    timings: list[dict[str, Any]] = []
    concat_files: list[Path] = []
    cursor = 0.0
    sr = int(getattr(model, "sr", SAMPLE_RATE))

    for idx, sc in enumerate(scenes, start=1):
        sid = int(sc.get("scene_id") or sc.get("beat_id") or idx)
        raw_text = str(sc.get("narration_text") or sc.get("text") or "").strip()
        tts_text = vp.shape_conversational_text(normalize_chatterbox_text(raw_text))
        clean_text = strip_emotion_tags_for_captions(raw_text)
        seg_wav = seg_dir / f"line_{sid:03d}.wav"

        if not tts_text:
            _write_silence_wav(seg_wav, 2.2, sample_rate=sr)
        else:
            prosody_cfg, pause_sec = vp.infer_beat_prosody(clean_text, idx, len(scenes))
            kwargs = vp.filter_supported_kwargs(
                model,
                prosody_cfg,
                voice_ref=None if prepared_conds else voice_ref,
            )
            word_cnt = max(1, len(clean_text.split()))
            max_ok_sec = max(4.8, word_cnt * 0.72 + 1.2)
            min_ok_sec = max(0.6, word_cnt * 0.16)
            wav_cpu = None
            for attempt in range(3):
                attempt_kwargs = dict(kwargs)
                if attempt > 0 and "temperature" in attempt_kwargs:
                    attempt_kwargs["temperature"] = max(0.35, float(attempt_kwargs["temperature"]) - 0.12 * attempt)
                with torch.inference_mode():
                    wav_tensor = model.generate(tts_text, **attempt_kwargs)
                if wav_tensor.dim() == 1:
                    wav_tensor = wav_tensor.unsqueeze(0)
                cand_cpu = wav_tensor.detach().cpu().float()
                cand_dur = cand_cpu.shape[1] / float(sr)
                wav_cpu = cand_cpu
                if min_ok_sec <= cand_dur <= max_ok_sec:
                    break
                print(
                    f"[TTS] Retry {attempt + 1}/2 on line {sid}: {cand_dur:.2f}s out of bounds "
                    f"[{min_ok_sec:.1f}s..{max_ok_sec:.1f}s] for {word_cnt} words",
                    flush=True,
                )
            pad_samples = int(sr * pause_sec)
            padded = torch.cat([wav_cpu, torch.zeros((wav_cpu.shape[0], pad_samples))], dim=1)
            import soundfile as _sf; _sf.write(str(seg_wav), padded.detach().cpu().numpy().T, sr)

        dur = max(1.4, _get_wav_duration(seg_wav))
        sc["duration_sec"] = round(dur, 3)
        timings.append({
            "scene_id": sid,
            "text": clean_text,
            "start_sec": round(cursor, 3),
            "end_sec": round(cursor + dur, 3),
            "duration_sec": round(dur, 3),
        })
        cursor += dur
        concat_files.append(seg_wav)
        if idx == 1 or idx % 5 == 0 or idx == len(scenes):
            report_progress(f"TTS: synthesized {idx}/{len(scenes)} lines ({cursor:.1f}s total)")

    concat_list = seg_dir / "concat.txt"
    concat_list.write_text(
        "\n".join(f"file '{p.resolve().as_posix()}'" for p in concat_files) + "\n",
        encoding="utf-8",
    )
    raw_master = out_wav.parent / "raw_narration.wav"
    subprocess.run(
        [
            "ffmpeg", "-y", "-f", "concat", "-safe", "0",
            "-i", str(concat_list),
            "-c:a", "pcm_s16le", "-ar", str(SAMPLE_RATE), "-ac", "1",
            str(raw_master),
        ],
        check=True,
    )
    vp.apply_warm_commercial_master(raw_master, out_wav, sample_rate=SAMPLE_RATE)
    timings_out.write_text(json.dumps(timings, indent=2), encoding="utf-8")
    return out_wav


def _extract_label(scene: dict[str, Any], text: str) -> str:
    ov = str(scene.get("overlay_text") or "").strip()
    if ov:
        return ov[:28].upper()
    m_time = re.search(r"\b(\d{1,2}:\d{2}\s*(?:AM|PM)?)\b", text, re.I)
    if m_time:
        return m_time.group(1).upper()
    if "two fourteen" in text.lower():
        return "2:14 AM"
    m_num = re.search(r"\b(\d[\d,]*\s*(?:YEARS AGO|MILLION|BILLION|PERCENT|%|HOURS|DAYS|SECONDS|STUDIES))\b", text, re.I)
    if m_num:
        return m_num.group(1).upper()
    return ""


def _split_into_visual_subbeats(text: str, start: float, end: float) -> list[dict[str, Any]]:
    """Split narration lines into interactive visual sub-beats so each concrete action gets its own animation."""
    dur = max(0.8, end - start)
    clean = re.sub(r"\s+", " ", str(text or "")).strip()
    has_action_list = bool(
        re.search(r",\s+(?:or\s+|and\s+)?[a-z]+(?:ing\b|\s+into\b|\s+off\b)", clean, flags=re.IGNORECASE)
        or "—" in clean
    )
    min_dur = 2.6 if has_action_list else 4.0
    min_words = 7 if has_action_list else 10
    if dur < min_dur or len(clean.split()) < min_words:
        return [{"text": clean, "start": round(start, 3), "end": round(end, 3)}]

    raw_parts = re.split(
        r"(?<=,)\s+|\s*—\s*|\s+(?=(?:and your brain|and then|but then|while |when |an awkward|until |because |or turning|or stepping|or replying))",
        clean,
        flags=re.IGNORECASE,
    )
    parts: list[str] = []
    for seg in raw_parts:
        s = seg.strip(" ,—")
        if not s:
            continue
        if parts and len(s.split()) < 3:
            parts[-1] = (parts[-1] + " " + s).strip()
        else:
            parts.append(s)

    max_parts = min(4 if has_action_list else 3, max(2, int(dur // 1.4)))
    while len(parts) > max_parts:
        best_i = min(range(len(parts) - 1), key=lambda i: len(parts[i]) + len(parts[i + 1]))
        parts[best_i : best_i + 2] = [parts[best_i] + ", " + parts[best_i + 1]]

    if len(parts) <= 1:
        return [{"text": clean, "start": round(start, 3), "end": round(end, 3)}]

    weights = [max(5, len(p)) for p in parts]
    tot_w = float(sum(weights))
    out: list[dict[str, Any]] = []
    cur = start
    for i, (p, w) in enumerate(zip(parts, weights)):
        nxt = end if i == len(parts) - 1 else round(cur + dur * (w / tot_w), 3)
        out.append({"text": p, "start": round(cur, 3), "end": round(nxt, 3)})
        cur = nxt
    return out


def _detect_subbeat_direction(
    clause: str,
    full_scene: str,
    idx_in_scene: int,
    sc_hints: dict[str, Any] | None = None,
) -> dict[str, Any]:
    sc_hints = sc_hints or {}
    low = clause.lower()
    full_low = full_scene.lower()

    tm = re.search(r"\b(\d{1,2}:\d{2})(?:\s*(am|pm))?\b", full_scene, flags=re.I)
    if tm:
        ampm = (tm.group(2) or "").upper()
        if not ampm:
            ampm = "AM" if any(k in full_low for k in ("morning", "midnight", "2:", "3:", "4:")) else "PM"
        clock_text = f"{tm.group(1)} {ampm}".strip()
    else:
        clock_text = "2:14 AM"

    yr = re.search(r"\b(five|ten|three|two|four|six|seven|eight|nine|\d+)\s+years?\s+ago\b", low, flags=re.I)
    is_flashback = bool(
        yr or any(k in low for k in ("replay", "years ago", "high school", "childhood", "awkward wave", "five years", "flashback", "high definition"))
    )
    is_bedroom_ctx = any(k in full_low for k in ("bed", "bedroom", "2:14", "two fourteen", "3:00", "three am", "2 am", "pitch black", "midnight", "asleep", "sleep", "pillow", "blanket", "bedside"))
    is_sudden = any(k in low for k in ("suddenly", "jolt", "wakes", "snaps", "bolt", "panics", "alert", "replays"))

    prompt_low = str(sc_hints.get("prompt") or "").lower()
    match_txt = f"{low} {prompt_low}" if idx_in_scene == 0 else low

    action = "explain_gesture"
    face = "talking"
    env = "studio_explainer"
    camera = "wide_zoom_in"
    prop = ""
    label = ""
    matched_specific = True

    def _has_word(hay: str, words: tuple[str, ...]) -> bool:
        return any(re.search(r"\b" + re.escape(w) + r"\b", hay) for w in words)

    if any(k in low for k in ("voice note", "voicemail", "voice message", "audio note", "play a voice", "playing a voice", "listen back", "recorded voice", "hearing yourself", "hear yourself", "sound on recordings")) or (
        idx_in_scene == 0 and any(k in prompt_low for k in ("voice note", "voicemail", "playing audio", "smartphone audio"))
    ):
        action = "voice_note_play"
        face = "cringe" if any(k in low for k in ("hate", "cringe", "weird", "awful")) else "shock"
        env = "phone_voice_note"
        camera = "punch_closeup"
        label = "VOICE NOTE" if "voice note" in low else ""
    elif any(k in low for k in ("bone conduction", "skull", "bones", "cochlea", "eardrum", "ear canal", "inside your head", "through air and")) or (
        idx_in_scene == 0 and any(k in prompt_low for k in ("skull", "bone conduction", "cochlea", "ear canal"))
    ):
        action = "chin_think"
        face = "thinking"
        env = "skull_sound_waves"
        camera = "wide_zoom_in"
        label = "BONE CONDUCTION" if "bone" in low or "skull" in low else ""
    elif any(k in low for k in ("microphone", "podcast", "recording studio", "record your voice", "catches outer air")) or _has_word(low, ("mic", "mics")) or (
        idx_in_scene == 0 and any(k in prompt_low for k in ("microphone", "podcast mic", "recording booth"))
    ):
        action = "explain_gesture"
        face = "talking"
        env = "mic_studio"
        camera = "punch_closeup"
        label = "MICROPHONE" if "microphone" in low else ""
    elif any(k in low for k in ("bass amp", "bass", "frequenc", "high-pitched", "low-pitched", "acoustic", "sound wave", "equalizer", "decibel", "resonance", "vibrat")) or (
        idx_in_scene == 0 and any(k in prompt_low for k in ("bass amp", "equalizer", "sound waves", "frequency"))
    ):
        action = "explain_gesture"
        face = "happy" if any(k in low for k in ("warm", "cozy", "rich", "boost")) else "thinking"
        env = "audio_equalizer"
        camera = "wide_zoom_in"
        label = "BASS AMP" if "bass" in low else ("FREQUENCIES" if "frequenc" in low else "")
    elif any(k in low for k in ("headphones", "earbuds", "music", "melody", "playlist", "chills", "goosebumps", "one chord", "favorite song", "listening to a song")) or (
        idx_in_scene == 0 and any(k in prompt_low for k in ("headphones", "music notes", "earbuds"))
    ):
        action = "explain_gesture"
        face = "happy"
        env = "headphones_music"
        camera = "wide_zoom_in"
    elif any(k in low for k in ("waiting", "hourglass", "time speeds up", "feels longer", "count seconds", "countdown", "years feel shorter", "clock")) or (
        idx_in_scene == 0 and any(k in prompt_low for k in ("hourglass", "giant clock", "waiting room"))
    ):
        action = "chin_think"
        face = "worried" if any(k in low for k in ("hurt", "worse", "longer", "anxiet")) else "thinking"
        env = "time_clock"
        camera = "wide_zoom_in"
    elif any(k in low for k in ("brush your teeth", "brushing your teeth", "brushing teeth", "toothbrush", "bathroom sink")) or (
        idx_in_scene == 0 and any(k in prompt_low for k in ("toothbrush", "bathroom sink", "brushing"))
    ):
        action = "brush_teeth"
        face = "neutral"
        env = "bathroom_sink"
        camera = "punch_closeup"
        label = "BRUSHING TEETH" if "teeth" in low or "toothbrush" in match_txt else ""
    elif any(k in low for k in ("shower", "bathtub", "shampoo")) or (
        idx_in_scene == 0 and "shower" in prompt_low
    ):
        action = "showering"
        face = "shock" if is_sudden else "neutral"
        env = "shower_room"
        camera = "wide_zoom_in"
        label = "IN THE SHOWER" if "shower" in low else ""
    elif any(k in low for k in ("bedside lamp", "turn off the lamp", "turning off the lamp", "turning off the bedside", "switch off a small", "switch off the lamp", "lights click off", "lights go out", "lights out")) or (
        idx_in_scene == 0 and any(k in prompt_low for k in ("switch off a small", "bedside lamp", "turn off"))
    ):
        action = "lamp_switch"
        face = "neutral"
        env = "bedroom_night"
        camera = "punch_closeup"
        prop = "lamp_toggle"
        label = "LIGHTS OUT" if "lights" in low or "lamp" in low else ""
    elif any(k in low for k in ("doorway", "threshold", "kitchen", "walked into a room", "walk into a room", "enter a room", "new room", "event boundary")) or (
        idx_in_scene == 0 and any(k in prompt_low for k in ("doorway", "kitchen", "threshold"))
    ):
        action = "chin_think" if any(k in low for k in ("clueless", "forget", "forgot", "why you", "blank", "glitch")) else "walking"
        face = "thinking" if action == "chin_think" else "neutral"
        env = "doorway_room"
        camera = "wide_zoom_in"
        label = "DOORWAY EFFECT" if "doorway" in low else ("EVENT BOUNDARY" if "boundary" in low else "")
    elif any(k in low for k in ("waiter", "enjoy your meal", "cafe", "restaurant", "barista", "coffee shop", "unpaid table", "table order", "check was settled")) or (
        idx_in_scene == 0 and any(k in prompt_low for k in ("cafe table", "plate of food", "waiter", "coffee shop"))
    ):
        action = "awkward_wave" if any(k in low for k in ("you too", "awkward", "nervous", "embarrass")) else "explain_gesture"
        face = "awkward" if action == "awkward_wave" else "talking"
        env = "cafe_table"
        camera = "punch_closeup"
        prop = "cafe_plate"
        label = "YOU TOO!" if "you too" in low else ""
    elif any(k in low for k in ("couch", "sofa", "living room")) or (
        idx_in_scene == 0 and any(k in prompt_low for k in ("couch", "living room", "sofa"))
    ):
        action = "chin_think" if any(k in low for k in ("clueless", "forget", "why")) else "explain_gesture"
        face = "awkward" if any(k in low for k in ("awkward", "silent", "flat")) else "neutral"
        env = "living_room"
        camera = "wide_zoom_in"
    elif (not is_flashback) and (
        any(k in low for k in ("sidewalk", "street", "walking past", "walk past", "ten-minute walk", "10-minute walk", "outside"))
        or (idx_in_scene == 0 and any(k in prompt_low for k in ("sidewalk", "pastel street")))
    ):
        action = "awkward_wave" if any(k in low for k in ("wave", "waving")) else "walking"
        face = "awkward" if action == "awkward_wave" else "happy"
        env = "street_walk"
        camera = "pan_right"
    elif any(k in low for k in ("wave", "waving", "waved", "greet", "hello")):
        action = "awkward_wave"
        face = "awkward"
        env = "flashback_hallway" if is_flashback else "social_spotlight"
        camera = "flashback_zoom"
        label = yr.group(0).upper() if yr else ("CRISP HD" if "high definition" in low else "AWKWARD WAVE")
    elif any(k in low for k in ("amygdala", "hippocampus", "cortisol", "dopamine", "prefrontal cortex", "neuron", "synapse")):
        if any(k in low for k in ("threat", "primal", "fear", "panic", "stress", "alarm", "danger", "overload", "spike")):
            action = "clutch_head"
            face = "shock"
            camera = "shake_cringe"
        elif any(k in low for k in ("dopamine", "reward", "pleasure", "spark", "happy")):
            action = "explain_gesture"
            face = "happy"
            camera = "punch_closeup"
        else:
            action = "chin_think"
            face = "thinking"
            camera = "wide_zoom_in"
        env = "brain_lab"
    elif any(k in low for k in ("cringe", "embarrass", "shame", "regret", "humiliat", "hide", "mortif", "stomach drops", "wince")):
        action = "clutch_head"
        face = "cringe"
        env = "bedroom_night" if is_bedroom_ctx else "social_spotlight"
        camera = "shake_cringe"
    elif any(k in low for k in ("pitch black", "asleep", "sleep", "2:14", "two fourteen", "in the morning", "midnight", "dark room", "3 am", "three am", "2 am", "quiet room")) and is_bedroom_ctx and not any(k in low for k in ("suddenly", "replay", "replays", "jolt", "jolts", "bolt", "awake", "cringe")):
        action = "sleeping"
        face = "sleeping"
        env = "bedroom_night"
        camera = "wide_zoom_in"
        prop = "lamp_off" if any(k in low for k in ("pitch black", "dark", "asleep", "sleep", "two fourteen", "2:14", "morning")) else "lamp_on"
    elif is_sudden and is_bedroom_ctx and not any(k in low for k in ("wave", "waving")):
        action = "bolt_awake"
        face = "shock"
        env = "bedroom_night"
        camera = "punch_closeup"
        prop = "brain_ping"
        label = "MEMORY REPLAY" if "replay" in low or "brain" in low else ""
    elif _has_word(low, ("phone", "smartphone", "iphone", "scroll", "scrolling", "texting", "screen", "notification", "doomscroll")) or "social media" in low or "mobile app" in low:
        action = "phone_scroll"
        face = "worried" if any(k in low for k in ("anxiet", "bad", "doom", "late", "stress")) else "neutral"
        env = "bedroom_night" if is_bedroom_ctx else "desk_work"
        camera = "punch_closeup"
    elif any(k in low for k in ("run", "running", "flee", "chase", "escape", "predator", "hunt", "sprint")):
        action = "running"
        face = "shock"
        env = "ancient_world" if any(k in full_low for k in ("ancient", "ice age", "tribe", "ancestor", "cave", "evolution", "survival")) else "studio_explainer"
        camera = "pan_right"
    elif any(k in low for k in ("type", "typing", "laptop", "computer", "work", "study", "desk", "email", "office", "deadline")):
        action = "typing"
        face = "thinking"
        env = "desk_work"
        camera = "wide_zoom_in"
    elif _has_word(low, ("money", "dollar", "dollars", "cost", "price", "economy", "salary", "paycheck", "bank", "invest", "wealth", "debt", "billionaire")) or (_has_word(low, ("rich", "poor")) and not any(k in full_low for k in ("frequenc", "bass", "sound", "voice", "flavor", "taste", "memory", "sleep"))):
        action = "money_toss"
        face = "worried" if any(k in low for k in ("cost", "poor", "debt", "lose", "broke")) else "happy"
        env = "money_economy"
        camera = "pan_right"
    elif any(k in low for k in ("subscribe", "comment", "tap like", "hit like", "tell me", "drop a comment", "let me know")):
        action = "awkward_wave"
        face = "happy"
        env = "social_spotlight"
        camera = "wide_zoom_in"
    elif any(k in low for k in ("threat", "primal", "fear", "panic", "anxiety", "stress", "danger", "alarm", "amygdala", "cortisol")):
        action = "clutch_head"
        face = "shock" if any(k in low for k in ("primal", "panic", "alarm", "threat", "4+", "amygdala")) else "worried"
        env = "brain_lab" if any(k in low for k in ("amygdala", "cortisol", "primal")) else "social_spotlight"
        camera = "shake_cringe"
    elif any(k in low for k in ("eye contact", "stare", "staring", "spotlight", "awkward", "stranger", "watched", "judg", "embarrass")):
        action = "awkward_wave" if any(k in low for k in ("wave", "stranger", "awkward")) else "explain_gesture"
        face = "happy" if "magnetic" in low else ("shock" if any(k in low for k in ("4+", "four", "stare", "staring")) else "worried")
        env = "social_spotlight"
        camera = "punch_closeup"
    elif any(k in low for k in ("brain", "cortex", "chemical", "signal", "memory")):
        action = "chin_think"
        face = "thinking"
        env = "brain_lab"
        camera = "wide_zoom_in"
    elif any(k in low for k in ("percent", "%", "million", "billion", "most people", "everyone", "crowd", "study found", "research", "tribe", "group")):
        action = "explain_gesture"
        face = "talking"
        env = "crowd_stat"
        camera = "dolly_out"
    elif any(k in low for k in ("versus", " vs ", "compared to", "on the other hand", "instead of", "difference", "two types")):
        action = "explain_gesture"
        face = "talking"
        env = "split_compare"
        camera = "wide_zoom_in"
    elif any(k in low for k in ("ancient", "ice age", "evolution", "ancestor", "savanna", "cave", "mammoth", "fire")):
        action = "walking"
        face = "worried"
        env = "ancient_world"
        camera = "pan_left"
    elif any(k in low for k in ("walk", "walking", "stroll", "enter", "leave", "hallway", "street")):
        action = "walking"
        face = "neutral"
        env = "flashback_hallway" if is_flashback else "studio_explainer"
        camera = "pan_right"
    elif any(k in low for k in ("eye contact", "stare", "staring", "spotlight", "awkward", "stranger", "watched", "judg", "embarrass")):
        action = "awkward_wave" if any(k in low for k in ("wave", "stranger", "awkward")) else "clutch_head"
        face = "shock" if any(k in low for k in ("threat", "4+", "four", "stare", "staring")) else "worried"
        env = "social_spotlight"
        camera = "punch_closeup"
    elif any(k in low for k in ("threat", "primal", "fear", "panic", "anxiety", "stress", "danger", "alarm", "amygdala", "cortisol")):
        action = "clutch_head"
        face = "shock" if any(k in low for k in ("primal", "panic", "alarm", "threat")) else "worried"
        env = "brain_lab" if any(k in low for k in ("amygdala", "cortisol", "brain", "primal")) else "social_spotlight"
        camera = "shake_cringe"
    elif any(k in low for k in ("subscribe", "comment", "tap like", "hit like", "tell me", "drop a comment", "let me know")):
        action = "awkward_wave"
        face = "happy"
        env = "social_spotlight"
        camera = "wide_zoom_in"
    elif any(k in low for k in ("laugh", "smile", "happy", "joy", "excited", "win", "relief", "calm", "drops noticeably", "break the loop", "magnetic", "control")):
        action = "explain_gesture"
        face = "happy"
        env = "split_compare" if any(k in low for k in ("drops", "loop", "control", "magnetic")) else "studio_explainer"
        camera = "wide_zoom_in"
    elif any(k in low for k in ("angry", "mad", "furious", "rage", "hate", "annoy")):
        action = "clutch_head"
        face = "angry"
        env = "social_spotlight"
        camera = "shake_cringe"
    elif any(k in low for k in ("wait", "think", "wonder", "question", "why", "realize", "idea", "secret", "quirk", "bias", "wire")):
        action = "chin_think"
        face = "thinking"
        env = "brain_lab" if any(k in low for k in ("wire", "mind", "bias", "quirk", "brain")) else "studio_explainer"
        camera = "punch_closeup"
    elif is_bedroom_ctx:
        action = "sleeping" if idx_in_scene == 0 and not is_sudden else "bolt_awake"
        face = "sleeping" if action == "sleeping" else "shock"
        env = "bedroom_night"
        camera = "wide_zoom_in" if action == "sleeping" else "punch_closeup"
    else:
        matched_specific = False

    if idx_in_scene == 0:
        if sc_hints.get("action") and not (env == "bedroom_night" and action == "sleeping"):
            action = str(sc_hints["action"])
        if sc_hints.get("face") and not (env == "bedroom_night" and face == "sleeping"):
            face = str(sc_hints["face"])
        if sc_hints.get("env"):
            env = str(sc_hints["env"])
        if sc_hints.get("camera"):
            camera = str(sc_hints["camera"])

    if not label:
        pct = re.search(r"\b\d+(?:\.\d+)?%\b", clause)
        if pct:
            label = pct.group(0)
        elif "high definition" in low:
            label = "CRISP HD"
        elif env == "brain_lab":
            for term in ("amygdala", "dopamine", "cortisol", "hippocampus", "prefrontal cortex", "threat system"):
                if term in low:
                    label = term.upper()
                    break

    return {
        "action": action,
        "face": face,
        "env": env,
        "camera": camera,
        "prop": prop,
        "clock_text": clock_text,
        "label": label,
        "is_flashback": is_flashback,
        "matched_specific": matched_specific,
    }


def _format_caption_numbers(text: str) -> str:
    s = str(text or "")
    repls = [
        (r"\btwo fourteen\b", "2:14"),
        (r"\bthree am\b", "3 AM"),
        (r"\btwo am\b", "2 AM"),
        (r"\b100 percent\b", "100%"),
        (r"\bone hundred percent\b", "100%"),
    ]
    for pat, rep in repls:
        s = re.sub(pat, rep, s, flags=re.IGNORECASE)
    return s


def _chunk_captions(text: str, start: float, end: float, *, max_words: int = 4) -> list[dict[str, Any]]:
    cleaned = _format_caption_numbers(text)
    words = [w for w in re.sub(r"\s+", " ", cleaned).strip().split(" ") if w]
    if not words:
        return []
    chunks: list[str] = []
    cur: list[str] = []
    punct_min = max(2, max_words - 1)
    for w in words:
        cur.append(w)
        if len(cur) >= max_words or (len(cur) >= punct_min and w.endswith((",", ".", "!", "?", ";"))):
            chunks.append(" ".join(cur))
            cur = []
    if cur:
        if chunks and len(cur) == 1:
            chunks[-1] = chunks[-1] + " " + cur[0]
        else:
            chunks.append(" ".join(cur))
    dur = max(0.4, end - start)
    weights = [max(3, len(c)) for c in chunks]
    tot = float(sum(weights))
    out: list[dict[str, Any]] = []
    t = start
    for i, (c, w) in enumerate(zip(chunks, weights)):
        nxt = end if i == len(chunks) - 1 else round(t + dur * (w / tot), 3)
        out.append({"text": c, "start": round(t, 3), "end": round(nxt, 3)})
        t = nxt
    return out


def _cast_co_persona(text: str) -> tuple[str, str, str]:
    """Automatically cast supporting character persona, action & face from beat narration."""
    low = str(text or "").lower()
    if any(k in low for k in ("boss", "manager", "interviewer", "supervisor", "ceo", "teacher", "professor")):
        return ("boss", "explain_gesture", "angry" if any(w in low for w in ("mad", "angry", "strict", "yell", "fired", "deadline")) else "thinking")
    if any(k in low for k in ("scientist", "researcher", "psychologist", "neuroscientist", "doctor", "study", "experiment", "research", "lab")):
        return ("scientist", "explain_gesture", "happy")
    if any(k in low for k in ("friends", "group", "party", "dinner", "everyone", "team")):
        return ("friend_group", "awkward_wave", "happy")
    if any(k in low for k in ("partner", "wife", "husband", "girlfriend", "boyfriend", "mom", "dad", "parent", "family", "loved one")):
        return ("partner", "explain_gesture", "happy")
    if any(k in low for k in ("friend", "coworker", "colleague", "buddy", "classmate", "crush")):
        return ("friend", "awkward_wave", "happy")
    if any(k in low for k in ("stranger", "barista", "waiter", "cashier", "neighbor", "someone", "people", "person", "they")):
        return ("stranger", "chin_think", "thinking")
    return ("", "chin_think", "thinking")


def build_director_plan(
    scenes: list[dict[str, Any]],
    timings: list[dict[str, Any]],
    *,
    caption_max_words: int = 4,
) -> list[dict[str, Any]]:
    plan: list[dict[str, Any]] = []
    alt_envs = [
        "studio_explainer",
        "brain_lab",
        "split_compare",
        "crowd_stat",
        "desk_work",
        "social_spotlight",
    ]
    alt_idx = 0
    prev_env = ""
    prev_action = ""
    for i, sc in enumerate(scenes):
        tm = timings[i] if i < len(timings) else {"start": i * 4.0, "end": (i + 1) * 4.0}
        st = float(tm.get("start_sec", tm.get("start", i * 4.0)))
        en = float(tm.get("end_sec", tm.get("end", st + 4.0)))
        raw_text = strip_emotion_tags_for_captions(str(sc.get("narration_text") or sc.get("text") or ""))
        subbeats = _split_into_visual_subbeats(raw_text, st, en)
        for j, sb in enumerate(subbeats):
            d = _detect_subbeat_direction(sb["text"], raw_text, j, sc_hints=sc)
            env_choice = d["env"]
            is_intentional_seq = (
                (env_choice == prev_env and d["action"] != prev_action and d.get("matched_specific"))
                or (env_choice == "bedroom_night" and prev_env == "bedroom_night" and prev_action in ("sleeping", "lamp_switch") and d["action"] in ("bolt_awake", "lamp_switch", "clutch_head"))
            )
            if prev_env and env_choice == prev_env and not is_intentional_seq and not d.get("matched_specific"):
                for _ in range(len(alt_envs)):
                    cand_env = alt_envs[alt_idx % len(alt_envs)]
                    alt_idx += 1
                    if cand_env != prev_env:
                        env_choice = cand_env
                        break
            prev_env = env_choice
            prev_action = d["action"]
            beat_label = d["label"] or str(sc.get("visual_label") or "").strip().upper()
            plan.append({
                "scene_id": int(sc.get("scene_id") or (i + 1)),
                "sub_id": j,
                "start": float(sb["start"]),
                "end": float(sb["end"]),
                "text": sb["text"],
                "env": env_choice,
                "action": d["action"],
                "face": d["face"],
                "camera": d["camera"],
                "prop": d["prop"],
                "clock_text": d["clock_text"],
                "label": beat_label,
                "is_flashback": d["is_flashback"],
                "co_persona": _cast_co_persona(sb["text"])[0],
                "co_action": _cast_co_persona(sb["text"])[1],
                "co_face": _cast_co_persona(sb["text"])[2],
                "prompt": str(sc.get("prompt") or "").strip(),
                "custom_scene": sc.get("custom_scene") if isinstance(sc.get("custom_scene"), dict) else None,
                "captions": _chunk_captions(sb["text"], float(sb["start"]), float(sb["end"]), max_words=caption_max_words),
            })
    # Automatically compose unique AI SVG environments + character interactions for every beat when GEMINI_API_KEY is set
    if os.environ.get("SKIP_AI_SCENE_COMPOSER", "").strip() != "1":
        try:
            _kw_dir = str(Path(__file__).resolve().parent)
            if _kw_dir not in sys.path:
                sys.path.append(_kw_dir)
            import ai_scene_composer as _asc  # type: ignore
            _asc.compose_custom_scenes(plan)
        except Exception as _exc:
            print(f"[AI Scene Composer] Fallback to built-in sets ({_exc})", flush=True)
    return plan


INK_ENGINE_JS = r"""
const S = document.getElementById('s');
const PLAN = window.__PLAN__ || [];

function cl(v, a, b) { return Math.max(a, Math.min(b, v)); }
function pr(t, a, b) { return cl((t - a) / Math.max(0.001, b - a), 0, 1); }
function easeOut(x) { return 1 - Math.pow(1 - cl(x, 0, 1), 3); }
function easeInOut(x) { x = cl(x, 0, 1); return x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2; }
function back(x) { x = cl(x, 0, 1); const c1 = 1.70158, c3 = c1 + 1; return 1 + c3 * Math.pow(x - 1, 3) + c1 * Math.pow(x - 1, 2); }
function esc(str) {
  return String(str || '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

const DEFS = `<defs>
  <linearGradient id="nightWall" x1="0" y1="0" x2="0" y2="1">
    <stop offset="0%" stop-color="#0b1020"/><stop offset="65%" stop-color="#131c31"/><stop offset="100%" stop-color="#1b2640"/>
  </linearGradient>
  <linearGradient id="nightFloor" x1="0" y1="0" x2="0" y2="1">
    <stop offset="0%" stop-color="#141a29"/><stop offset="100%" stop-color="#0a0e18"/>
  </linearGradient>
  <linearGradient id="woodDark" x1="0" y1="0" x2="0" y2="1">
    <stop offset="0%" stop-color="#6b4c38"/><stop offset="50%" stop-color="#563c2b"/><stop offset="100%" stop-color="#3f2b1e"/>
  </linearGradient>
  <linearGradient id="blanketBlue" x1="0" y1="0" x2="0" y2="1">
    <stop offset="0%" stop-color="#4e89c9"/><stop offset="55%" stop-color="#3568a3"/><stop offset="100%" stop-color="#224775"/>
  </linearGradient>
  <linearGradient id="pillowGrad" x1="0" y1="0" x2="0" y2="1">
    <stop offset="0%" stop-color="#eef3fa"/><stop offset="100%" stop-color="#c4cfdf"/>
  </linearGradient>
  <radialGradient id="moonCone" cx="76%" cy="24%" r="65%">
    <stop offset="0%" stop-color="#b8d4ff" stop-opacity="0.22"/>
    <stop offset="50%" stop-color="#7aa2e3" stop-opacity="0.07"/>
    <stop offset="100%" stop-color="#0b1020" stop-opacity="0"/>
  </radialGradient>
  <radialGradient id="lampGlow" cx="50%" cy="45%" r="55%">
    <stop offset="0%" stop-color="#ffe580" stop-opacity="0.48"/>
    <stop offset="45%" stop-color="#f5b942" stop-opacity="0.16"/>
    <stop offset="100%" stop-color="#f5b942" stop-opacity="0"/>
  </radialGradient>
  <linearGradient id="hallWall" x1="0" y1="0" x2="0" y2="1">
    <stop offset="0%" stop-color="#f2efe6"/><stop offset="68%" stop-color="#e5dfd0"/><stop offset="100%" stop-color="#d4ccb8"/>
  </linearGradient>
  <linearGradient id="hallFloor" x1="0" y1="0" x2="0" y2="1">
    <stop offset="0%" stop-color="#cfc7b4"/><stop offset="100%" stop-color="#b5ac96"/>
  </linearGradient>
  <linearGradient id="brainBg" x1="0" y1="0" x2="0" y2="1">
    <stop offset="0%" stop-color="#0d1324"/><stop offset="100%" stop-color="#18223d"/>
  </linearGradient>
  <radialGradient id="brainGlow" cx="50%" cy="45%" r="50%">
    <stop offset="0%" stop-color="#ff6b9d" stop-opacity="0.28"/><stop offset="100%" stop-color="#0d1324" stop-opacity="0"/>
  </radialGradient>
  <linearGradient id="skyWarm" x1="0" y1="0" x2="0" y2="1">
    <stop offset="0%" stop-color="#3a4c7a"/><stop offset="50%" stop-color="#d47a57"/><stop offset="100%" stop-color="#f2c47c"/>
  </linearGradient>
  <linearGradient id="paperBg" x1="0" y1="0" x2="0" y2="1">
    <stop offset="0%" stop-color="#fcfaf5"/><stop offset="100%" stop-color="#f0ebe0"/>
  </linearGradient>
  <radialGradient id="spotCone" cx="50%" cy="10%" r="75%">
    <stop offset="0%" stop-color="#fff9db" stop-opacity="0.34"/>
    <stop offset="65%" stop-color="#ffe066" stop-opacity="0.08"/>
    <stop offset="100%" stop-color="#090b12" stop-opacity="0"/>
  </radialGradient>
  <linearGradient id="deskWall" x1="0" y1="0" x2="0" y2="1">
    <stop offset="0%" stop-color="#e8edf5"/><stop offset="100%" stop-color="#d3dce8"/>
  </linearGradient>
  <filter id="softShadow" x="-15%" y="-15%" width="130%" height="130%">
    <feDropShadow dx="0" dy="5" stdDeviation="5" flood-color="#000000" flood-opacity="0.25"/>
  </filter>
  <filter id="paperShadow" x="-10%" y="-10%" width="125%" height="125%">
    <feDropShadow dx="3" dy="4" stdDeviation="3" flood-color="#000000" flood-opacity="0.22"/>
  </filter>
</defs>`;

const PERSONAS = {
  hero: {
    skin: '#fde5c8', skinShadow: '#efc89d',
    hair: '#7a4c2d', hairHi: '#9b6640', hairStyle: 'messy',
    outfit: '#2c405e', outfitShadow: '#1e2d45', collar: '#22334c',
    outfitStyle: 'hoodie', glasses: false
  },
  friend: {
    skin: '#ebc09b', skinShadow: '#d4a37a',
    hair: '#24232a', hairHi: '#42404d', hairStyle: 'bob',
    outfit: '#d6504b', outfitShadow: '#b03935', collar: '#f7f3eb',
    outfitStyle: 'sweater', glasses: 'round'
  },
  compare: {
    skin: '#c98e5e', skinShadow: '#ab7244',
    hair: '#1f1b18', hairHi: '#3d3630', hairStyle: 'curly',
    outfit: '#d69e2e', outfitShadow: '#b37f1c', collar: '#fffdf8',
    outfitStyle: 'sweater', glasses: 'rect'
  },
  ancient: {
    skin: '#f2c9a0', skinShadow: '#d9ab7e',
    hair: '#5a351d', hairHi: '#7d4d2e', hairStyle: 'shaggy',
    outfit: '#9c6633', outfitShadow: '#7a4d22', collar: '#6e431c',
    outfitStyle: 'fur', glasses: false
  },
  boss: {
    skin: '#f5d2b3', skinShadow: '#dfb794',
    hair: '#6c757d', hairHi: '#adb5bd', hairStyle: 'neat',
    outfit: '#2b303a', outfitShadow: '#1b1f26', collar: '#ffffff',
    outfitStyle: 'suit', glasses: 'rect'
  },
  scientist: {
    skin: '#f3cfb3', skinShadow: '#dcaf8e',
    hair: '#5c3a21', hairHi: '#855736', hairStyle: 'wavy',
    outfit: '#f4f7fb', outfitShadow: '#d7e0ec', collar: '#2a9d8f',
    outfitStyle: 'labcoat', glasses: 'round'
  },
  stranger: {
    skin: '#f8dcc4', skinShadow: '#e3bfa0',
    hair: '#c98a3a', hairHi: '#e3ac5d', hairStyle: 'neat',
    outfit: '#3d7a5a', outfitShadow: '#2b5941', collar: '#eef5f0',
    outfitStyle: 'sweater', glasses: false
  },
  partner: {
    skin: '#e8b996', skinShadow: '#cfa07d',
    hair: '#6e2c1e', hairHi: '#964230', hairStyle: 'wavy',
    outfit: '#7c4d8a', outfitShadow: '#5d3769', collar: '#f7eef9',
    outfitStyle: 'sweater', glasses: false
  }
};

function drawFace(cx, cy, r, t, lt, face, action, persona) {
  const P = persona || PERSONAS.hero;
  let o = '';
  // Warm cel-shaded cartoon head matching channel profile/banner mascot
  o += `<circle cx="${cx}" cy="${cy}" r="${r}" fill="${P.skin}" stroke="#141414" stroke-width="3.6"/>`;
  o += `<path d="M${cx + r*0.26} ${cy - r*0.88} A${r*0.95} ${r*0.95} 0 0 1 ${cx + r*0.16} ${cy + r*0.92} A${r*0.72} ${r*0.82} 0 0 0 ${cx + r*0.26} ${cy - r*0.88} Z" fill="${P.skinShadow}" opacity="0.72"/>`;

  const blink = (Math.sin(t * 2.1 + 0.7) > 0.965);
  const dart = Math.sin(t * 3.1) * 2.0;
  const ex = r * 0.31;
  const ey = cy + r * 0.02;

  // Helper: distinct persona hairstyle + optional glasses
  const drawHair = () => {
    const s = r / 34;
    let g = `<g transform="translate(${cx},${cy}) scale(${s.toFixed(3)})">`;
    if (P.glasses === 'round') {
      g += `<circle cx="-11" cy="1" r="8.5" fill="#ffffff" fill-opacity="0.18" stroke="#141414" stroke-width="2.4"/>`;
      g += `<circle cx="11" cy="1" r="8.5" fill="#ffffff" fill-opacity="0.18" stroke="#141414" stroke-width="2.4"/>`;
      g += `<line x1="-2.5" y1="1" x2="2.5" y2="1" stroke="#141414" stroke-width="2.4"/>`;
    } else if (P.glasses === 'rect') {
      g += `<rect x="-20" y="-6" width="16" height="12" rx="3" fill="#ffffff" fill-opacity="0.18" stroke="#141414" stroke-width="2.4"/>`;
      g += `<rect x="4" y="-6" width="16" height="12" rx="3" fill="#ffffff" fill-opacity="0.18" stroke="#141414" stroke-width="2.4"/>`;
      g += `<line x1="-4" y1="0" x2="4" y2="0" stroke="#141414" stroke-width="2.4"/>`;
    }
    if (P.hairStyle === 'bob') {
      g += `<path d="M-36 14 C-40 -14 -34 -38 0 -41 C34 -38 40 -14 36 14 C33 4 30 -12 24 -18 C12 -22 -12 -22 -24 -18 C-30 -12 -33 4 -36 14 Z"
        fill="${P.hair}" stroke="#141414" stroke-width="3.2" stroke-linejoin="round"/>`;
      g += `<path d="M-16 -30 Q0 -36 16 -29" fill="none" stroke="${P.hairHi}" stroke-width="2.2" stroke-linecap="round" opacity="0.7"/>`;
    } else if (P.hairStyle === 'curly') {
      g += `<path d="M-34 -6 C-42 -16 -38 -32 -26 -35 C-22 -46 -6 -48 2 -41 C12 -48 27 -44 30 -33 C40 -28 40 -13 33 -6 C28 -16 20 -20 12 -18 C6 -23 -6 -23 -12 -18 C-20 -20 -28 -16 -34 -6 Z"
        fill="${P.hair}" stroke="#141414" stroke-width="3.2" stroke-linejoin="round"/>`;
      g += `<circle cx="-18" cy="-30" r="4" fill="${P.hairHi}" opacity="0.45"/><circle cx="0" cy="-35" r="4.5" fill="${P.hairHi}" opacity="0.45"/><circle cx="18" cy="-30" r="4" fill="${P.hairHi}" opacity="0.45"/>`;
    } else if (P.hairStyle === 'shaggy') {
      g += `<path d="M-38 6 L-34 -10 L-40 -22 L-24 -36 L-12 -46 L2 -38 L16 -46 L28 -34 L40 -22 L34 -10 L38 6 L28 -14 L14 -20 L0 -15 L-14 -20 L-28 -14 Z"
        fill="${P.hair}" stroke="#141414" stroke-width="3.2" stroke-linejoin="round"/>`;
    } else if (P.hairStyle === 'neat') {
      g += `<path d="M-34 -6 C-36 -26 -20 -40 4 -40 C24 -40 36 -26 34 -6 C30 -16 20 -21 6 -21 C-8 -21 -22 -18 -34 -6 Z"
        fill="${P.hair}" stroke="#141414" stroke-width="3.2" stroke-linejoin="round"/>`;
      g += `<path d="M-16 -31 Q4 -36 22 -28" fill="none" stroke="${P.hairHi}" stroke-width="2.4" stroke-linecap="round" opacity="0.75"/>`;
    } else if (P.hairStyle === 'wavy') {
      g += `<path d="M-37 18 C-42 -8 -36 -38 0 -42 C36 -38 42 -8 37 18 C33 6 31 -12 24 -19 C14 -23 2 -18 -8 -22 C-18 -24 -28 -16 -31 -4 C-33 4 -35 12 -37 18 Z"
        fill="${P.hair}" stroke="#141414" stroke-width="3.2" stroke-linejoin="round"/>`;
      g += `<path d="M-18 -30 Q0 -36 18 -29" fill="none" stroke="${P.hairHi}" stroke-width="2.3" stroke-linecap="round" opacity="0.7"/>`;
    } else {
      g += `<path d="M-34 -4 C-39 -18 -34 -33 -20 -38 C-14 -46 0 -46 8 -40 C16 -47 29 -42 32 -32 C39 -26 38 -12 34 -4 C31 -14 25 -19 18 -18 C14 -24 4 -24 -4 -20 C-12 -24 -22 -22 -28 -15 C-31 -11 -33 -8 -34 -4 Z"
        fill="${P.hair}" stroke="#141414" stroke-width="3.2" stroke-linejoin="round"/>`;
      g += `<path d="M-18 -31 Q-5 -37 7 -32" fill="none" stroke="${P.hairHi}" stroke-width="2.4" stroke-linecap="round" opacity="0.75"/>`;
      g += `<path d="M8 -33 Q19 -36 26 -28" fill="none" stroke="${P.hairHi}" stroke-width="2.2" stroke-linecap="round" opacity="0.7"/>`;
    }
    g += `</g>`;
    return g;
  };

  if (face === 'sleeping') {
    o += `<path d="M${cx-ex-6} ${ey} Q${cx-ex} ${ey+6} ${cx-ex+6} ${ey}" fill="none" stroke="#141414" stroke-width="2.8" stroke-linecap="round"/>`;
    o += `<path d="M${cx+ex-6} ${ey} Q${cx+ex} ${ey+6} ${cx+ex+6} ${ey}" fill="none" stroke="#141414" stroke-width="2.8" stroke-linecap="round"/>`;
    o += `<ellipse cx="${cx}" cy="${cy + r*0.42}" rx="${3.5 + Math.sin(t*1.6)*1.2}" ry="${2.4 + Math.sin(t*1.6)*0.9}" fill="#141414" opacity="0.8"/>`;
    o += drawHair();
    const z1 = (t * 0.55) % 1;
    const z2 = (t * 0.55 + 0.5) % 1;
    o += `<text x="${cx + r*0.95 + z1*26}" y="${cy - r*0.5 - z1*42}" font-family="DejaVu Sans,sans-serif" font-weight="800" font-size="${14 + z1*8}" fill="#a9c6f0" opacity="${(1-z1)*0.9}">Z</text>`;
    o += `<text x="${cx + r*1.15 + z2*24}" y="${cy - r*0.7 - z2*40}" font-family="DejaVu Sans,sans-serif" font-weight="800" font-size="${11 + z2*7}" fill="#a9c6f0" opacity="${(1-z2)*0.8}">z</text>`;
    return o;
  }

  if (face === 'shock') {
    const pop = back(pr(lt, 0, 0.25));
    const er = 7.6 * cl(pop, 0.7, 1.15);
    o += `<path d="M${cx-ex-8} ${ey-13} Q${cx-ex} ${ey-19} ${cx-ex+7} ${ey-12}" fill="none" stroke="#141414" stroke-width="2.6" stroke-linecap="round"/>`;
    o += `<path d="M${cx+ex-7} ${ey-12} Q${cx+ex} ${ey-19} ${cx+ex+8} ${ey-13}" fill="none" stroke="#141414" stroke-width="2.6" stroke-linecap="round"/>`;
    o += `<circle cx="${cx-ex}" cy="${ey}" r="${er}" fill="#ffffff" stroke="#141414" stroke-width="2.5"/>`;
    o += `<circle cx="${cx+ex}" cy="${ey}" r="${er}" fill="#ffffff" stroke="#141414" stroke-width="2.5"/>`;
    o += `<circle cx="${cx-ex+dart*0.5}" cy="${ey}" r="2.6" fill="#141414"/>`;
    o += `<circle cx="${cx+ex+dart*0.5}" cy="${ey}" r="2.6" fill="#141414"/>`;
    o += `<ellipse cx="${cx}" cy="${cy + r*0.44}" rx="7" ry="${9 + Math.sin(t*14)*1.2}" fill="#141414"/>`;
    o += drawHair();
    const flash = 0.65 + 0.35 * Math.sin(t * 22);
    for (let a = -150; a <= -30; a += 30) {
      const rad = a * Math.PI / 180;
      const x1 = cx + Math.cos(rad) * (r + 10), y1 = cy + Math.sin(rad) * (r + 10);
      const x2 = cx + Math.cos(rad) * (r + 23), y2 = cy + Math.sin(rad) * (r + 23);
      o += `<line x1="${x1.toFixed(1)}" y1="${y1.toFixed(1)}" x2="${x2.toFixed(1)}" y2="${y2.toFixed(1)}" stroke="#e63946" stroke-width="3.2" stroke-linecap="round" opacity="${flash.toFixed(2)}"/>`;
    }
    return o;
  }

  if (face === 'cringe') {
    o += `<ellipse cx="${cx-ex-4}" cy="${cy+r*0.24}" rx="7.5" ry="4" fill="#ff7b89" opacity="0.45"/>`;
    o += `<ellipse cx="${cx+ex+4}" cy="${cy+r*0.24}" rx="7.5" ry="4" fill="#ff7b89" opacity="0.45"/>`;
    o += `<path d="M${cx-ex-7} ${ey-5} L${cx-ex+4} ${ey} L${cx-ex-7} ${ey+5}" fill="none" stroke="#141414" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>`;
    o += `<path d="M${cx+ex+7} ${ey-5} L${cx+ex-4} ${ey} L${cx+ex+7} ${ey+5}" fill="none" stroke="#141414" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>`;
    o += `<path d="M${cx-13} ${cy+r*0.44} Q${cx-6} ${cy+r*0.32} ${cx} ${cy+r*0.44} Q${cx+6} ${cy+r*0.56} ${cx+13} ${cy+r*0.44}" fill="none" stroke="#141414" stroke-width="3" stroke-linecap="round"/>`;
    o += drawHair();
    const sw = (t * 1.4) % 1;
    o += `<path d="M${cx+r*0.86} ${cy-r*0.25 + sw*20} Q${cx+r*0.86+5} ${cy-r*0.25+sw*20+9} ${cx+r*0.86} ${cy-r*0.25+sw*20+12} Q${cx+r*0.86-5} ${cy-r*0.25+sw*20+9} ${cx+r*0.86} ${cy-r*0.25+sw*20} Z" fill="#5bc0eb" stroke="#141414" stroke-width="1.6" opacity="${(1-sw*0.7).toFixed(2)}"/>`;
    return o;
  }

  if (face === 'awkward') {
    o += `<ellipse cx="${cx-ex-3}" cy="${cy+r*0.24}" rx="7.5" ry="4" fill="#ff7b89" opacity="0.5"/>`;
    o += `<ellipse cx="${cx+ex+3}" cy="${cy+r*0.24}" rx="7.5" ry="4" fill="#ff7b89" opacity="0.5"/>`;
    o += `<path d="M${cx-ex-7} ${ey-9} L${cx-ex+6} ${ey-14}" stroke="#141414" stroke-width="2.6" stroke-linecap="round"/>`;
    o += `<path d="M${cx+ex-6} ${ey-14} L${cx+ex+7} ${ey-9}" stroke="#141414" stroke-width="2.6" stroke-linecap="round"/>`;
    if (blink) {
      o += `<line x1="${cx-ex-5}" y1="${ey}" x2="${cx-ex+5}" y2="${ey}" stroke="#141414" stroke-width="2.8"/>`;
      o += `<line x1="${cx+ex-5}" y1="${ey}" x2="${cx+ex+5}" y2="${ey}" stroke="#141414" stroke-width="2.8"/>`;
    } else {
      o += `<circle cx="${cx-ex}" cy="${ey}" r="5.6" fill="#ffffff" stroke="#141414" stroke-width="2.2"/>`;
      o += `<circle cx="${cx+ex}" cy="${ey}" r="5.6" fill="#ffffff" stroke="#141414" stroke-width="2.2"/>`;
      o += `<circle cx="${cx-ex+2.2}" cy="${ey}" r="2.4" fill="#141414"/>`;
      o += `<circle cx="${cx+ex+2.2}" cy="${ey}" r="2.4" fill="#141414"/>`;
    }
    o += `<rect x="${cx-12}" y="${cy+r*0.33}" width="24" height="9.5" rx="4.5" fill="#ffffff" stroke="#141414" stroke-width="2.4"/>`;
    o += `<line x1="${cx-11}" y1="${cy+r*0.33+4.8}" x2="${cx+11}" y2="${cy+r*0.33+4.8}" stroke="#141414" stroke-width="1.4"/>`;
    o += `<line x1="${cx-4}" y1="${cy+r*0.33}" x2="${cx-4}" y2="${cy+r*0.33+9.5}" stroke="#141414" stroke-width="1.3"/>`;
    o += `<line x1="${cx+4}" y1="${cy+r*0.33}" x2="${cx+4}" y2="${cy+r*0.33+9.5}" stroke="#141414" stroke-width="1.3"/>`;
    o += drawHair();
    const sw = (t * 1.1) % 1;
    o += `<path d="M${cx-r*0.86} ${cy-r*0.32 + sw*22} Q${cx-r*0.86+5} ${cy-r*0.32+sw*22+9} ${cx-r*0.86} ${cy-r*0.32+sw*22+12} Q${cx-r*0.86-5} ${cy-r*0.32+sw*22+9} ${cx-r*0.86} ${cy-r*0.32+sw*22} Z" fill="#5bc0eb" stroke="#141414" stroke-width="1.6" opacity="${(1-sw*0.65).toFixed(2)}"/>`;
    return o;
  }

  // Eyebrows (expressive raised-brow mascot style)
  if (face === 'angry') {
    o += `<line x1="${cx-ex-7}" y1="${ey-13}" x2="${cx-ex+7}" y2="${ey-7}" stroke="#141414" stroke-width="2.8" stroke-linecap="round"/>`;
    o += `<line x1="${cx+ex+7}" y1="${ey-13}" x2="${cx+ex-7}" y2="${ey-7}" stroke="#141414" stroke-width="2.8" stroke-linecap="round"/>`;
  } else if (face === 'thinking') {
    o += `<line x1="${cx-ex-6}" y1="${ey-11}" x2="${cx-ex+6}" y2="${ey-11}" stroke="#141414" stroke-width="2.5" stroke-linecap="round"/>`;
    o += `<path d="M${cx+ex-6} ${ey-13} Q${cx+ex} ${ey-18} ${cx+ex+6} ${ey-13}" fill="none" stroke="#141414" stroke-width="2.5" stroke-linecap="round"/>`;
  } else if (face === 'worried') {
    o += `<line x1="${cx-ex-6}" y1="${ey-9}" x2="${cx-ex+6}" y2="${ey-14}" stroke="#141414" stroke-width="2.5" stroke-linecap="round"/>`;
    o += `<line x1="${cx+ex-6}" y1="${ey-14}" x2="${cx+ex+6}" y2="${ey-9}" stroke="#141414" stroke-width="2.5" stroke-linecap="round"/>`;
  } else {
    // Signature curious raised-brow mascot look
    o += `<path d="M${cx-ex-6} ${ey-11} Q${cx-ex} ${ey-14} ${cx-ex+6} ${ey-11}" fill="none" stroke="#141414" stroke-width="2.4" stroke-linecap="round"/>`;
    o += `<path d="M${cx+ex-6} ${ey-13} Q${cx+ex} ${ey-18} ${cx+ex+6} ${ey-12}" fill="none" stroke="#141414" stroke-width="2.4" stroke-linecap="round"/>`;
  }

  // Expressive vertical-oval cartoon eyes
  if (blink) {
    o += `<line x1="${cx-ex-5}" y1="${ey}" x2="${cx-ex+5}" y2="${ey}" stroke="#141414" stroke-width="2.8" stroke-linecap="round"/>`;
    o += `<line x1="${cx+ex-5}" y1="${ey}" x2="${cx+ex+5}" y2="${ey}" stroke="#141414" stroke-width="2.8" stroke-linecap="round"/>`;
  } else {
    o += `<ellipse cx="${cx-ex+dart*0.5}" cy="${ey}" rx="3.4" ry="5.0" fill="#141414"/>`;
    o += `<ellipse cx="${cx+ex+dart*0.5}" cy="${ey}" rx="3.4" ry="5.0" fill="#141414"/>`;
  }

  // Mouths (warm comic grin on happy, natural talking mouth on default)
  if (face === 'happy') {
    o += `<path d="M${cx-12} ${cy+r*0.30} Q${cx} ${cy+r*0.64} ${cx+12} ${cy+r*0.30} Z" fill="#141414" stroke="#141414" stroke-width="2.2" stroke-linejoin="round"/>`;
    o += `<path d="M${cx-9.5} ${cy+r*0.32} L${cx+9.5} ${cy+r*0.32} Q${cx} ${cy+r*0.44} ${cx-9.5} ${cy+r*0.32} Z" fill="#ffffff"/>`;
    o += `<ellipse cx="${cx}" cy="${cy+r*0.50}" rx="5.5" ry="3.0" fill="#e88c7d"/>`;
  } else if (face === 'worried' || face === 'angry') {
    o += `<path d="M${cx-10} ${cy+r*0.48} Q${cx} ${cy+r*0.34} ${cx+10} ${cy+r*0.48}" fill="none" stroke="#141414" stroke-width="2.8" stroke-linecap="round"/>`;
  } else if (face === 'thinking') {
    o += `<line x1="${cx-7}" y1="${cy+r*0.42}" x2="${cx+8}" y2="${cy+r*0.38}" stroke="#141414" stroke-width="2.8" stroke-linecap="round"/>`;
  } else {
    const open = 2.6 + Math.abs(Math.sin(t * 11.5)) * 6.2;
    o += `<ellipse cx="${cx}" cy="${cy+r*0.42}" rx="8.0" ry="${open.toFixed(1)}" fill="#141414"/>`;
    if (open > 4.2) {
      o += `<ellipse cx="${cx}" cy="${cy+r*0.42 + open*0.38}" rx="4.4" ry="${(open*0.34).toFixed(1)}" fill="#e88c7d"/>`;
    }
  }
  o += drawHair();
  return o;
}

function drawCharacter(x, y, scale, t, lt, action, face, opts) {
  opts = opts || {};
  const P = PERSONAS[opts.persona] || PERSONAS.hero;
  const hoodie = opts.hoodie !== false;
  const inBed = !!opts.inBed;
  const breath = Math.sin(t * 2.6) * 2.5;
  const shiver = (action === 'clutch_head') ? Math.sin(t * 36) * 2.2 : 0;
  const walkBob = (action === 'walking' || action === 'running') ? Math.abs(Math.sin(t * (action === 'running' ? 11 : 6))) * -9 : 0;
  const joltY = (action === 'bolt_awake') ? (1 - back(pr(lt, 0, 0.35))) * 28 : 0;

  let o = `<g transform="translate(${(x + shiver).toFixed(1)},${(y + walkBob + joltY).toFixed(1)}) scale(${scale})">`;
  if (!inBed) o += `<ellipse cx="0" cy="118" rx="34" ry="8" fill="#000000" opacity="0.18"/>`;

  const neckY = -28 + breath * 0.5;
  const hipY = 48;

  if (!inBed) {
    if (action === 'running') {
      const ph = t * 11, l1 = Math.sin(ph) * 26, l2 = Math.sin(ph + Math.PI) * 26;
      o += `<path d="M-6 ${hipY} L${l1.toFixed(1)} ${hipY+36} L${(l1-14).toFixed(1)} ${hipY+66}" fill="none" stroke="#141414" stroke-width="5.4" stroke-linecap="round" stroke-linejoin="round"/>`;
      o += `<path d="M6 ${hipY} L${l2.toFixed(1)} ${hipY+36} L${(l2-14).toFixed(1)} ${hipY+66}" fill="none" stroke="#141414" stroke-width="5.4" stroke-linecap="round" stroke-linejoin="round"/>`;
    } else if (action === 'walking') {
      const l1 = Math.sin(t * 6) * 18, l2 = -l1;
      o += `<line x1="-6" y1="${hipY}" x2="${l1.toFixed(1)}" y2="114" stroke="#141414" stroke-width="5.4" stroke-linecap="round"/>`;
      o += `<line x1="6" y1="${hipY}" x2="${l2.toFixed(1)}" y2="114" stroke="#141414" stroke-width="5.4" stroke-linecap="round"/>`;
    } else {
      o += `<line x1="-8" y1="${hipY}" x2="-16" y2="114" stroke="#141414" stroke-width="5.4" stroke-linecap="round"/>`;
      o += `<line x1="8" y1="${hipY}" x2="16" y2="114" stroke="#141414" stroke-width="5.4" stroke-linecap="round"/>`;
    }
  }

  // Arms helper: crisp cartoon sleeves matching persona outfit + persona skin hands
  const drawArm = (pathD, endX, endY) => {
    let a = '';
    if (hoodie && P.outfitStyle !== 'fur') {
      a += `<path d="${pathD}" fill="none" stroke="#141414" stroke-width="11.5" stroke-linecap="round" stroke-linejoin="round"/>`;
      a += `<path d="${pathD}" fill="none" stroke="${P.outfit}" stroke-width="6.2" stroke-linecap="round" stroke-linejoin="round"/>`;
    } else {
      a += `<path d="${pathD}" fill="none" stroke="#141414" stroke-width="5.2" stroke-linecap="round" stroke-linejoin="round"/>`;
    }
    if (endX !== undefined && endY !== undefined) {
      a += `<circle cx="${Number(endX).toFixed(1)}" cy="${Number(endY).toFixed(1)}" r="5.6" fill="${P.skin}" stroke="#141414" stroke-width="2.4"/>`;
    }
    return a;
  };

  if (hoodie) {
    if (P.outfitStyle === 'fur') {
      // Caveman fur tunic (Ink Explainer ancient human style)
      o += `<path d="M-24 ${neckY+8} L22 ${neckY+16} L28 ${hipY+8} L16 ${hipY+2} L4 ${hipY+10} L-8 ${hipY+2} L-20 ${hipY+10} L-28 ${hipY+4} Z" fill="${P.outfit}" stroke="#141414" stroke-width="3.6" stroke-linejoin="round"/>`;
      o += `<circle cx="-10" cy="${neckY+28}" r="4.5" fill="${P.outfitShadow}"/><circle cx="10" cy="${neckY+42}" r="5.5" fill="${P.outfitShadow}"/><circle cx="-4" cy="${neckY+52}" r="4" fill="${P.outfitShadow}"/>`;
      o += `<rect x="-6" y="${neckY-4}" width="12" height="10" rx="3" fill="${P.skin}" stroke="#141414" stroke-width="2.4"/>`;
    } else {
      // Hoodie or sweater torso with cel-shading & collar
      o += `<path d="M-26 ${neckY+10} Q0 ${neckY-3} 26 ${neckY+10} L30 ${hipY+6} Q0 ${hipY+11} -30 ${hipY+6} Z" fill="${P.outfit}" stroke="#141414" stroke-width="3.6" stroke-linejoin="round"/>`;
      o += `<path d="M12 ${neckY+6} L26 ${neckY+10} L30 ${hipY+6} L16 ${hipY+8} Z" fill="${P.outfitShadow}" opacity="0.72"/>`;
      o += `<rect x="-6" y="${neckY-4}" width="12" height="10" rx="3" fill="${P.skin}" stroke="#141414" stroke-width="2.4"/>`;
      if (P.outfitStyle === 'hoodie') {
        o += `<path d="M-19 ${neckY+8} Q0 ${neckY+19} 19 ${neckY+8} Q12 ${neckY-1} 0 ${neckY+2} Q-12 ${neckY-1} -19 ${neckY+8} Z" fill="${P.collar}" stroke="#141414" stroke-width="2.8" stroke-linejoin="round"/>`;
        o += `<line x1="-6" y1="${neckY+14}" x2="-7" y2="${neckY+34}" stroke="#141414" stroke-width="2.6" stroke-linecap="round"/>`;
        o += `<line x1="6" y1="${neckY+14}" x2="7" y2="${neckY+34}" stroke="#141414" stroke-width="2.6" stroke-linecap="round"/>`;
      } else if (P.outfitStyle === 'suit') {
        o += `<polygon points="-10,${neckY+6} 10,${neckY+6} 0,${neckY+34}" fill="#ffffff" stroke="#141414" stroke-width="2.2" stroke-linejoin="round"/>`;
        o += `<polygon points="-3,${neckY+8} 3,${neckY+8} 5,${neckY+36} 0,${neckY+43} -5,${neckY+36}" fill="#d62828" stroke="#141414" stroke-width="1.8" stroke-linejoin="round"/>`;
      } else if (P.outfitStyle === 'labcoat') {
        o += `<polygon points="-11,${neckY+6} 11,${neckY+6} 0,${neckY+38}" fill="${P.collar}" stroke="#141414" stroke-width="2.2" stroke-linejoin="round"/>`;
        o += `<line x1="0" y1="${neckY+38}" x2="0" y2="${hipY+8}" stroke="#141414" stroke-width="2.4"/>`;
        o += `<rect x="8" y="${neckY+32}" width="12" height="14" rx="2" fill="#e9eff7" stroke="#141414" stroke-width="1.8"/>`;
      } else {
        o += `<path d="M-13 ${neckY+6} Q0 ${neckY+16} 13 ${neckY+6}" fill="none" stroke="${P.collar}" stroke-width="4" stroke-linecap="round"/>`;
        o += `<path d="M-13 ${neckY+6} Q0 ${neckY+16} 13 ${neckY+6}" fill="none" stroke="#141414" stroke-width="1.8" stroke-linecap="round"/>`;
      }
    }
  } else {
    o += `<line x1="0" y1="${neckY}" x2="0" y2="${hipY}" stroke="#141414" stroke-width="5.4" stroke-linecap="round"/>`;
  }

  const shY = neckY + 14;
  const sL = hoodie ? -22 : 0;
  const sR = hoodie ? 22 : 0;

  if (action === 'awkward_wave') {
    o += drawArm(`M${sL} ${shY} L-30 ${shY+26} L-22 ${shY+50}`, -22, shY+50);
    const wave = Math.sin(t * 10.5) * 18;
    const hx = 56 + wave * 0.85, hy = shY - 44 + Math.abs(wave) * 0.22;
    o += drawArm(`M${sR} ${shY} L40 ${shY-12} L${hx.toFixed(1)} ${hy.toFixed(1)}`, hx, hy);
    o += `<path d="M${(hx+11).toFixed(1)} ${(hy-10).toFixed(1)} Q${(hx+18).toFixed(1)} ${hy.toFixed(1)} ${(hx+11).toFixed(1)} ${(hy+10).toFixed(1)}" fill="none" stroke="#141414" stroke-width="2.2" opacity="0.6"/>`;
    o += `<path d="M${(hx-11).toFixed(1)} ${(hy-10).toFixed(1)} Q${(hx-18).toFixed(1)} ${hy.toFixed(1)} ${(hx-11).toFixed(1)} ${(hy+10).toFixed(1)}" fill="none" stroke="#141414" stroke-width="2.2" opacity="0.6"/>`;
  } else if (action === 'clutch_head') {
    o += drawArm(`M${sL} ${shY} L-44 ${shY-12} L-34 ${neckY-34}`, -34, neckY-34);
    o += drawArm(`M${sR} ${shY} L44 ${shY-12} L34 ${neckY-34}`, 34, neckY-34);
  } else if (action === 'chin_think') {
    o += drawArm(`M${sL} ${shY} L-30 ${shY+28} L-18 ${shY+48}`, -18, shY+48);
    o += drawArm(`M${sR} ${shY} L34 ${shY+16} L12 ${neckY-2}`, 12, neckY-2);
  } else if (action === 'phone_scroll') {
    const thumb = Math.sin(t * 8) * 3;
    o += drawArm(`M${sL} ${shY} L-22 ${shY+24} L12 ${shY+18}`, 12, shY+18);
    o += drawArm(`M${sR} ${shY} L28 ${shY+22} L18 ${(shY+16+thumb).toFixed(1)}`, 18, shY+16+thumb);
    o += `<rect x="12" y="${shY-4}" width="16" height="28" rx="3" fill="#74c0fc" stroke="#141414" stroke-width="2.6"/>`;
  } else if (action === 'typing') {
    const ty1 = Math.sin(t * 22) * 4, ty2 = Math.cos(t * 22) * 4;
    o += drawArm(`M${sL} ${shY} L-26 ${shY+22} L-12 ${(shY+32+ty1).toFixed(1)}`, -12, shY+32+ty1);
    o += drawArm(`M${sR} ${shY} L26 ${shY+22} L14 ${(shY+32+ty2).toFixed(1)}`, 14, shY+32+ty2);
  } else if (action === 'running') {
    const ph = t * 11, a1 = Math.sin(ph + Math.PI) * 26, a2 = Math.sin(ph) * 26;
    o += drawArm(`M${sL} ${shY} L${(sL+a1*0.8).toFixed(1)} ${shY+20} L${(sL+a1+14).toFixed(1)} ${shY+6}`, sL+a1+14, shY+6);
    o += drawArm(`M${sR} ${shY} L${(sR+a2*0.8).toFixed(1)} ${shY+20} L${(sR+a2+14).toFixed(1)} ${shY+6}`, sR+a2+14, shY+6);
  } else if (action === 'money_toss') {
    const toss = Math.sin(t * 5) * 10;
    o += drawArm(`M${sL} ${shY} L-32 ${shY+16} L-38 ${shY-6}`, -38, shY-6);
    o += drawArm(`M${sR} ${shY} L34 ${shY+12} L44 ${(shY-14+toss).toFixed(1)}`, 44, shY-14+toss);
    o += `<rect x="34" y="${(shY-34+toss).toFixed(1)}" width="26" height="14" rx="2" fill="#51cf66" stroke="#141414" stroke-width="2.2"/>`;
  } else if (action === 'bolt_awake') {
    o += drawArm(`M${sL} ${shY} L-36 ${shY+18}`, -36, shY+18);
    o += drawArm(`M${sR} ${shY} L36 ${shY+18}`, 36, shY+18);
  } else if (action === 'interact' && opts.interact) {
    const it = opts.interact;
    const motion = it.motion || 'reach';
    const prop = it.prop || 'none';
    const reachP = easeInOut(pr(lt, 0.04, 0.42));
    // Convert scene target (it.x, it.y) into character-local coordinates
    const relX = cl((Number(it.x || (x + 120)) - x) / Math.max(0.5, scale), -78, 92);
    const relY = cl((Number(it.y || (y - 30)) - y) / Math.max(0.5, scale), -72, 48);
    let animDx = 0, animDy = 0;
    if (motion === 'tap') animDy = Math.sin(t * 14) * 6;
    else if (motion === 'scrub') animDx = Math.sin(t * 16) * 8;
    else if (motion === 'wave') { animDx = Math.sin(t * 10) * 14; animDy = -Math.abs(Math.sin(t * 10)) * 5; }
    else if (motion === 'point' || motion === 'hold') animDy = Math.sin(t * 5) * 4;
    const hx = sR + (relX - sR) * reachP + animDx;
    const hy = shY + 12 + (relY - (shY + 12)) * reachP + animDy;
    const elbX = (sR + hx) * 0.5 + (relX >= 0 ? 10 : -10);
    const elbY = (shY + hy) * 0.5 + 10;
    o += drawArm(`M${sL} ${shY} L-28 ${shY+24} L-18 ${shY+46}`, -18, shY+46);
    o += drawArm(`M${sR} ${shY} L${elbX.toFixed(1)} ${elbY.toFixed(1)} L${hx.toFixed(1)} ${hy.toFixed(1)}`, hx, hy);
    // Render handheld interactive prop right in the character's hand
    if (prop === 'phone') {
      o += `<rect x="${(hx-8).toFixed(1)}" y="${(hy-26).toFixed(1)}" width="22" height="36" rx="4" fill="#1e293b" stroke="#141414" stroke-width="2.4"/>`;
      o += `<rect x="${(hx-5).toFixed(1)}" y="${(hy-22).toFixed(1)}" width="16" height="25" rx="2" fill="#38bdf8"/>`;
    } else if (prop === 'remote') {
      o += `<rect x="${(hx-6).toFixed(1)}" y="${(hy-20).toFixed(1)}" width="14" height="30" rx="4" fill="#334155" stroke="#141414" stroke-width="2.2"/><circle cx="${(hx+1).toFixed(1)}" cy="${(hy-12).toFixed(1)}" r="2.6" fill="#ff6b6b"/>`;
    } else if (prop === 'cup') {
      o += `<rect x="${(hx-9).toFixed(1)}" y="${(hy-14).toFixed(1)}" width="20" height="22" rx="4" fill="#fffdf8" stroke="#141414" stroke-width="2.4"/>`;
    } else if (prop === 'mic') {
      o += `<line x1="${hx.toFixed(1)}" y1="${(hy+10).toFixed(1)}" x2="${hx.toFixed(1)}" y2="${(hy-14).toFixed(1)}" stroke="#495057" stroke-width="5" stroke-linecap="round"/><circle cx="${hx.toFixed(1)}" cy="${(hy-18).toFixed(1)}" r="9" fill="#adb5bd" stroke="#141414" stroke-width="2.2"/>`;
    } else if (prop === 'toothbrush') {
      o += `<line x1="${(hx-20).toFixed(1)}" y1="${(hy-2).toFixed(1)}" x2="${(hx+10).toFixed(1)}" y2="${(hy+2).toFixed(1)}" stroke="#20c997" stroke-width="4" stroke-linecap="round"/>`;
    } else if (prop === 'book' || prop === 'paper') {
      o += `<rect x="${(hx-12).toFixed(1)}" y="${(hy-16).toFixed(1)}" width="24" height="28" rx="3" fill="#fffdf8" stroke="#141414" stroke-width="2.4"/>`;
    } else if (prop === 'trophy') {
      o += `<path d="M${(hx-10).toFixed(1)} ${(hy-22).toFixed(1)} L${(hx+10).toFixed(1)} ${(hy-22).toFixed(1)} L${(hx+6).toFixed(1)} ${(hy-4).toFixed(1)} L${(hx-6).toFixed(1)} ${(hy-4).toFixed(1)} Z" fill="#ffd43b" stroke="#141414" stroke-width="2.2"/>`;
    }
  } else if (action === 'voice_note_play') {
    const bob = Math.sin(t * 7) * 2.5;
    o += drawArm(`M${sL} ${shY} L-24 ${shY+24} L-14 ${shY+44}`, -14, shY+44);
    o += drawArm(`M${sR} ${shY} L36 ${shY+12} L46 ${(shY-12+bob).toFixed(1)}`, 46, shY-12+bob);
    o += `<rect x="38" y="${(shY-38+bob).toFixed(1)}" width="24" height="40" rx="4" fill="#1e293b" stroke="#141414" stroke-width="2.6"/><rect x="41" y="${(shY-33+bob).toFixed(1)}" width="18" height="28" rx="2" fill="#38bdf8"/>`;
  } else if (action === 'brush_teeth') {
    const scrub = Math.sin(t * 17) * 7.5;
    o += drawArm(`M${sL} ${shY} L-28 ${shY+26} L-18 ${shY+48}`, -18, shY+48);
    const hx = 14 + scrub, hy = neckY - 12 + Math.cos(t * 17) * 1.8;
    o += drawArm(`M${sR} ${shY} L36 ${shY+4} L${hx.toFixed(1)} ${hy.toFixed(1)}`, hx, hy);
    o += `<line x1="${(hx - 24).toFixed(1)}" y1="${(hy - 2).toFixed(1)}" x2="${(hx + 12).toFixed(1)}" y2="${(hy + 2).toFixed(1)}" stroke="#20c997" stroke-width="4.2" stroke-linecap="round"/>`;
    o += `<rect x="${(hx - 26).toFixed(1)}" y="${(hy - 8).toFixed(1)}" width="11" height="6" rx="2" fill="#ffffff" stroke="#141414" stroke-width="1.5"/>`;
    const b1 = 3.2 + Math.sin(t * 9) * 1.2, b2 = 2.6 + Math.cos(t * 11) * 1.1;
    o += `<circle cx="${(hx - 22).toFixed(1)}" cy="${(hy - 12).toFixed(1)}" r="${b1.toFixed(1)}" fill="#ffffff" stroke="#74c0fc" stroke-width="1.3" opacity="0.9"/>`;
    o += `<circle cx="${(hx - 12).toFixed(1)}" cy="${(hy - 15).toFixed(1)}" r="${b2.toFixed(1)}" fill="#ffffff" stroke="#74c0fc" stroke-width="1.3" opacity="0.85"/>`;
  } else if (action === 'showering') {
    const rub = Math.sin(t * 8) * 5;
    o += drawArm(`M${sL} ${shY} L-34 ${shY-14} L${(-24 + rub).toFixed(1)} ${(neckY-42).toFixed(1)}`, -24 + rub, neckY-42);
    o += drawArm(`M${sR} ${shY} L34 ${shY-14} L${(24 - rub).toFixed(1)} ${(neckY-42).toFixed(1)}`, 24 - rub, neckY-42);
  } else if (action === 'lamp_switch') {
    const reach = easeInOut(pr(lt, 0.06, 0.46)) * (1 - 0.55 * easeInOut(pr(lt, 0.58, 0.92)));
    const hx = 34 + reach * 86;
    const hy = shY + 12 - reach * 28;
    o += drawArm(`M${sL} ${shY} L-26 ${shY+22}`, -26, shY+22);
    o += drawArm(`M${sR} ${shY} L${(sR + 24 + reach * 34).toFixed(1)} ${(shY + 4 - reach * 12).toFixed(1)} L${hx.toFixed(1)} ${hy.toFixed(1)}`, hx, hy);
  } else if (action === 'sleeping') {
    o += drawArm(`M${sL} ${shY} L-24 ${shY+20}`);
    o += drawArm(`M${sR} ${shY} L24 ${shY+20}`);
  } else {
    const g1 = Math.sin(t * 4.2) * 12, g2 = Math.cos(t * 3.6) * 14;
    o += drawArm(`M${sL} ${shY} L-32 ${shY+18} L-40 ${(shY+4+g1).toFixed(1)}`, -40, shY+4+g1);
    o += drawArm(`M${sR} ${shY} L34 ${shY+10} L48 ${(shY-10+g2).toFixed(1)}`, 48, shY-10+g2);
  }

  o += drawFace(0, neckY - 34, 34, t, lt, face, action, P);
  o += `</g>`;
  return o;
}

function drawPaperLabel(text, x, y, lt, tilt) {
  if (!text || window.__IS_SHORT__) return '';
  const sc = back(pr(lt, 0.12, 0.48));
  const w = Math.max(120, text.length * 13 + 38);
  return `<g transform="translate(${x},${y}) rotate(${tilt || -2}) scale(${sc.toFixed(3)})" filter="url(#paperShadow)">
    <rect x="${-w/2}" y="-24" width="${w}" height="48" rx="6" fill="#fffdf8" stroke="#141414" stroke-width="3.2"/>
    <text x="0" y="7" text-anchor="middle" font-family="DejaVu Sans,sans-serif" font-weight="900" font-size="21" fill="#141414">${esc(text)}</text>
  </g>`;
}

function drawBedroom(sc, t, lt) {
  const bDur = Math.max(0.6, (sc.end || 3) - (sc.start || 0));
  const lampToggledOff = (sc.action === 'lamp_switch' || sc.prop === 'lamp_toggle') && (lt >= bDur * 0.46);
  const lampOff = sc.prop === 'lamp_off' || sc.action === 'sleeping' || lampToggledOff;
  const curtainSway = Math.sin(t * 1.4) * 5;
  let o = '';
  o += `<rect width="960" height="540" fill="url(#nightWall)"/>`;
  o += `<rect x="0" y="330" width="960" height="100" fill="#0f1628" opacity="0.7"/>`;
  o += `<line x1="0" y1="330" x2="960" y2="330" stroke="#223050" stroke-width="3"/>`;
  o += `<rect x="0" y="420" width="960" height="120" fill="url(#nightFloor)"/>`;
  o += `<line x1="0" y1="420" x2="960" y2="420" stroke="#090d16" stroke-width="3.5"/>`;

  o += `<g opacity="0.65">
    <rect x="74" y="94" width="112" height="140" rx="4" fill="#1b2640" stroke="#0b0f1a" stroke-width="4"/>
    <rect x="86" y="106" width="88" height="116" fill="#253456"/>
    <path d="M86 196 L116 154 L142 184 L156 168 L174 196 Z" fill="#17223a"/>
    <circle cx="150" cy="130" r="10" fill="#5e76a6" opacity="0.7"/>
  </g>`;

  o += `<g>
    <rect x="640" y="56" width="218" height="186" rx="4" fill="#070b15" stroke="#1f2c47" stroke-width="6"/>
    <circle cx="678" cy="96" r="2.2" fill="#e6f0ff" opacity="${(0.5+0.4*Math.sin(t*2.1)).toFixed(2)}"/>
    <circle cx="718" cy="138" r="1.8" fill="#e6f0ff" opacity="${(0.5+0.4*Math.cos(t*1.7)).toFixed(2)}"/>
    <circle cx="818" cy="196" r="2" fill="#e6f0ff" opacity="${(0.5+0.4*Math.sin(t*2.8)).toFixed(2)}"/>
    <circle cx="784" cy="112" r="24" fill="#ffe885"/>
    <circle cx="796" cy="105" r="22" fill="#070b15"/>
    <line x1="749" y1="56" x2="749" y2="242" stroke="#1f2c47" stroke-width="5"/>
    <line x1="640" y1="149" x2="858" y2="149" stroke="#1f2c47" stroke-width="5"/>
    <path d="M634 52 L666 52 Q${(670+curtainSway).toFixed(1)} 148 656 248 L634 248 Z" fill="#253352" stroke="#0d121f" stroke-width="2.5"/>
    <path d="M864 52 L832 52 Q${(828-curtainSway).toFixed(1)} 148 842 248 L864 248 Z" fill="#253352" stroke="#0d121f" stroke-width="2.5"/>
    <rect x="628" y="46" width="242" height="8" rx="4" fill="#3a281d" stroke="#141414" stroke-width="2"/>
    <rect x="630" y="240" width="238" height="10" rx="3" fill="#2b3a5c" stroke="#141414" stroke-width="2"/>
  </g>`;

  o += `<polygon points="642,242 856,242 620,540 240,540" fill="url(#moonCone)"/>`;
  for (let i = 0; i < 6; i++) {
    const mx = 420 + ((i * 73 + t * 14) % 340);
    const my = 180 + ((i * 49 + Math.sin(t + i) * 18) % 210);
    o += `<circle cx="${mx.toFixed(1)}" cy="${my.toFixed(1)}" r="1.8" fill="#cfe2ff" opacity="0.35"/>`;
  }

  o += `<g filter="url(#softShadow)">
    <rect x="614" y="328" width="184" height="114" rx="6" fill="url(#woodDark)" stroke="#141414" stroke-width="3.5"/>
    <rect x="626" y="342" width="160" height="40" rx="3" fill="#4c3425" stroke="#141414" stroke-width="2.4"/>
    <rect x="626" y="390" width="160" height="40" rx="3" fill="#4c3425" stroke="#141414" stroke-width="2.4"/>
    <circle cx="706" cy="362" r="5" fill="#d9a760" stroke="#141414" stroke-width="1.8"/>
    <circle cx="706" cy="410" r="5" fill="#d9a760" stroke="#141414" stroke-width="1.8"/>
    <rect x="624" y="290" width="92" height="38" rx="6" fill="#171b26" stroke="#141414" stroke-width="2.8"/>
    <text x="670" y="315" text-anchor="middle" font-family="DejaVu Sans Mono,monospace" font-weight="900" font-size="16" fill="#ff5964">${esc(sc.clock_text || '2:14 AM')}</text>
    <rect x="744" y="316" width="24" height="12" rx="3" fill="#3a3f4d" stroke="#141414" stroke-width="2.2"/>
    <rect x="752" y="294" width="8" height="24" fill="#5c6478" stroke="#141414" stroke-width="2"/>
    <polygon points="736,296 776,296 768,258 744,258" fill="${lampOff ? '#3d4559' : '#ffe066'}" stroke="#141414" stroke-width="2.8"/>
  </g>`;
  if (!lampOff) o += `<circle cx="756" cy="285" r="145" fill="url(#lampGlow)"/>`;
  if ((sc.action === 'lamp_switch' || sc.prop === 'lamp_toggle') && Math.abs(lt - bDur * 0.46) < 0.22) {
    o += `<g transform="translate(756,304)">
      <line x1="-18" y1="-8" x2="-28" y2="-14" stroke="#ffe066" stroke-width="3" stroke-linecap="round"/>
      <line x1="18" y1="-8" x2="28" y2="-14" stroke="#ffe066" stroke-width="3" stroke-linecap="round"/>
      <line x1="0" y1="-22" x2="0" y2="-32" stroke="#ffe066" stroke-width="3" stroke-linecap="round"/>
    </g>`;
  }

  o += `<g filter="url(#softShadow)">
    <rect x="182" y="196" width="352" height="186" rx="14" fill="url(#woodDark)" stroke="#141414" stroke-width="4"/>
    <rect x="200" y="212" width="316" height="130" rx="8" fill="#4b3426" stroke="#2d1e15" stroke-width="2"/>
    <rect x="220" y="232" width="276" height="124" rx="18" fill="url(#pillowGrad)" stroke="#141414" stroke-width="3.2"/>
    <path d="M234 295 Q358 308 482 295" fill="none" stroke="#adb9cc" stroke-width="2.5"/>
  </g>`;

  const charY = (sc.action === 'sleeping') ? 324 : 298;
  o += drawCharacter(358, charY - 8, 1.24, t, lt, sc.action, sc.face, { inBed: true });

  o += `<g filter="url(#softShadow)">
    <path d="M168 352 Q358 326 548 352 L554 468 Q358 482 162 468 Z" fill="url(#blanketBlue)" stroke="#141414" stroke-width="4"/>
    <path d="M170 366 Q358 340 546 366" fill="none" stroke="#85b4e8" stroke-width="4" opacity="0.65"/>
    <path d="M220 408 Q358 394 496 412" fill="none" stroke="#204470" stroke-width="3" opacity="0.55"/>
  </g>`;

  if (lampOff) o += `<rect width="960" height="540" fill="#040710" opacity="0.28"/>`;

  if (sc.prop === 'brain_ping') {
    const bp = back(pr(lt, 0.1, 0.45));
    o += `<g transform="translate(505,152) scale(${bp.toFixed(3)})" filter="url(#paperShadow)">
      <ellipse cx="0" cy="0" rx="58" ry="42" fill="#fffdf8" stroke="#141414" stroke-width="3.2"/>
      <circle cx="-44" cy="40" r="9" fill="#fffdf8" stroke="#141414" stroke-width="2.6"/>
      <circle cx="-62" cy="56" r="5.5" fill="#fffdf8" stroke="#141414" stroke-width="2.2"/>
      <path d="M-24 6 C-30 -16 -6 -24 2 -12 C12 -24 32 -14 24 6 C28 18 10 22 0 14 C-10 22 -28 18 -24 6 Z" fill="#ff8fab" stroke="#141414" stroke-width="2.6"/>
      <path d="M0 -12 L0 14" stroke="#141414" stroke-width="2"/>
    </g>`;
  }

  if (sc.label) o += drawPaperLabel(sc.label, 196, 86, lt, -3);
  return o;
}

function drawFlashbackHallway(sc, t, lt) {
  let o = '';
  o += `<rect width="960" height="540" fill="url(#hallWall)"/>`;
  o += `<rect x="0" y="388" width="960" height="152" fill="url(#hallFloor)"/>`;
  o += `<line x1="0" y1="388" x2="960" y2="388" stroke="#141414" stroke-width="3"/>`;
  for (let gx = -120; gx <= 1080; gx += 120) {
    o += `<line x1="${gx}" y1="540" x2="${480 + (gx - 480) * 0.45}" y2="388" stroke="#9e9580" stroke-width="1.8" opacity="0.55"/>`;
  }
  for (let lx = 50; lx <= 250; lx += 66) {
    o += `<rect x="${lx}" y="128" width="60" height="260" fill="#8ca3ba" stroke="#141414" stroke-width="2.8"/>`;
    o += `<line x1="${lx+12}" y1="150" x2="${lx+48}" y2="150" stroke="#141414" stroke-width="2.2"/>`;
    o += `<line x1="${lx+12}" y1="160" x2="${lx+48}" y2="160" stroke="#141414" stroke-width="2.2"/>`;
    o += `<rect x="${lx+44}" y="240" width="6" height="18" rx="2" fill="#e9ecef" stroke="#141414" stroke-width="1.8"/>`;
  }
  o += `<rect x="350" y="28" width="260" height="14" rx="4" fill="#ffffff" stroke="#141414" stroke-width="2.4"/>`;
  o += `<rect x="448" y="138" width="124" height="250" rx="3" fill="#c79e72" stroke="#141414" stroke-width="2.8"/>`;
  o += `<rect x="468" y="162" width="84" height="72" rx="2" fill="#d9e8f5" stroke="#141414" stroke-width="2.2"/>`;
  o += `<circle cx="556" cy="272" r="5" fill="#495057" stroke="#141414" stroke-width="1.8"/>`;
  o += `<rect x="642" y="148" width="166" height="114" rx="4" fill="#b8895a" stroke="#141414" stroke-width="2.8"/>`;
  o += `<rect x="654" y="160" width="142" height="90" fill="#d9b382"/>`;
  o += `<rect x="666" y="172" width="44" height="34" fill="#fffdf8" stroke="#141414" stroke-width="1.5"/>`;
  o += `<rect x="722" y="176" width="56" height="44" fill="#fff3bf" stroke="#141414" stroke-width="1.5"/>`;
  o += `<polygon points="360,42 600,42 740,388 220,388" fill="#ffffff" opacity="0.16"/>`;

  o += drawCharacter(340, 304, 1.38, t, lt, sc.action, sc.face, { hoodie: true });

  const walkX = 595 + cl(lt / Math.max(0.5, (sc.end || 3) - (sc.start || 0)), 0, 1) * 145;
  const hallCo = (sc.co_persona && sc.co_persona !== 'friend_group') ? sc.co_persona : 'friend';
  o += drawCharacter(walkX, 308, 1.28, t + 1.2, lt, 'walking', 'thinking', { persona: hallCo, hoodie: true });
  if (sc.co_persona === 'friend_group') o += drawCharacter(walkX + 96, 314, 1.22, t + 0.6, lt, 'walking', 'happy', { persona: 'partner', hoodie: true });
  const qBob = Math.sin(t * 4.5) * 4;
  o += `<g transform="translate(${(walkX - 42).toFixed(1)},${(198 + qBob).toFixed(1)})">
    <circle cx="0" cy="0" r="18" fill="#fffdf8" stroke="#141414" stroke-width="2.6"/>
    <text x="0" y="7" text-anchor="middle" font-family="DejaVu Sans,sans-serif" font-weight="900" font-size="22" fill="#e63946">?</text>
  </g>`;

  o += `<path d="M26 56 L26 26 L62 26 M934 56 L934 26 L898 26 M26 484 L26 514 L62 514 M934 484 L934 514 L898 514" fill="none" stroke="#141414" stroke-width="3.5" opacity="0.45"/>`;
  const recBlink = Math.sin(t * 6) > 0 ? 1 : 0.25;
  o += `<g transform="translate(808,56)">
    <rect x="-58" y="-18" width="116" height="36" rx="6" fill="#141414" opacity="0.82"/>
    <circle cx="-46" cy="0" r="5.5" fill="#ff4d4d" opacity="${recBlink}"/>
    <text x="10" y="6" text-anchor="middle" font-family="DejaVu Sans Mono,monospace" font-weight="800" font-size="15" fill="#ffffff">HD REPLAY</text>
  </g>`;

  if (sc.label) o += drawPaperLabel(sc.label, 178, 72, lt, -2);
  return o;
}

function drawBrainLab(sc, t, lt) {
  let o = `<rect width="960" height="540" fill="url(#brainBg)"/><circle cx="620" cy="240" r="240" fill="url(#brainGlow)"/>`;
  for (let gx = 40; gx < 960; gx += 60) o += `<line x1="${gx}" y1="0" x2="${gx}" y2="540" stroke="#2c3e66" stroke-width="1" opacity="0.28"/>`;
  for (let gy = 40; gy < 540; gy += 60) o += `<line x1="0" y1="${gy}" x2="960" y2="${gy}" stroke="#2c3e66" stroke-width="1" opacity="0.28"/>`;
  const pulse = 1 + Math.sin(t * 3.8) * 0.03;
  o += `<g transform="translate(640,235) scale(${pulse.toFixed(3)})">
    <path d="M-95 25 C-118 -58 -24 -105 8 -60 C46 -108 128 -55 96 25 C112 78 36 96 0 64 C-36 96 -112 78 -95 25 Z" fill="#ff8fab" fill-opacity="0.24" stroke="#ff8fab" stroke-width="4"/>
    <path d="M-56 -20 Q-20 -46 0 -10 Q28 -44 58 -16" fill="none" stroke="#ffd166" stroke-width="3.2" stroke-dasharray="14 8" stroke-dashoffset="${(-t*42).toFixed(1)}"/>
    <path d="M-46 24 Q0 0 48 22" fill="none" stroke="#74c0fc" stroke-width="3.2" stroke-dasharray="12 8" stroke-dashoffset="${(t*36).toFixed(1)}"/>
    <circle cx="-38" cy="-12" r="7" fill="#ffd166"/><circle cx="34" cy="-16" r="7" fill="#74c0fc"/><circle cx="0" cy="18" r="8" fill="#ff5964"/>
  </g>`;
  o += drawCharacter(255, 312, 1.34, t, lt, sc.action, sc.face, { hoodie: true });
  if (sc.co_persona === 'scientist') o += drawCharacter(825, 316, 1.24, t + 0.9, lt, 'explain_gesture', 'happy', { persona: 'scientist', hoodie: true });
  if (sc.label) o += drawPaperLabel(sc.label, 640, 84, lt, 2);
  return o;
}

function drawDeskWork(sc, t, lt) {
  let o = `<rect width="960" height="540" fill="url(#deskWall)"/><rect x="640" y="54" width="240" height="190" fill="#ffffff" stroke="#141414" stroke-width="3.5"/>`;
  for (let by = 72; by < 240; by += 18) o += `<line x1="640" y1="${by}" x2="880" y2="${by}" stroke="#b8c4d4" stroke-width="3"/>`;
  o += `<polygon points="640,244 880,244 720,540 420,540" fill="#ffffff" opacity="0.22"/>`;
  o += drawCharacter(390, 286, 1.30, t, lt, sc.action, sc.face, { hoodie: true, inBed: true });
  if (sc.co_persona && ['boss','friend','stranger','partner'].includes(sc.co_persona)) o += drawCharacter(715, 294, 1.26, t + 0.8, lt, sc.co_action || 'explain_gesture', sc.co_face || 'thinking', { persona: sc.co_persona, hoodie: true });
  o += `<g filter="url(#softShadow)">
    <rect x="130" y="346" width="700" height="24" rx="4" fill="url(#woodDark)" stroke="#141414" stroke-width="3.5"/>
    <rect x="166" y="370" width="24" height="150" fill="#4a3325" stroke="#141414" stroke-width="3"/>
    <rect x="770" y="370" width="24" height="150" fill="#4a3325" stroke="#141414" stroke-width="3"/>
    <polygon points="468,346 592,346 614,256 490,256" fill="#343a40" stroke="#141414" stroke-width="3"/>
    <polygon points="480,336 584,336 602,266 498,266" fill="#74c0fc" opacity="0.88"/>
    <rect x="250" y="302" width="38" height="44" rx="5" fill="#fffdf8" stroke="#141414" stroke-width="2.8"/>
    <path d="M288 312 Q304 312 304 324 Q304 336 288 336" fill="none" stroke="#141414" stroke-width="2.8"/>
  </g>`;
  const st = (t * 0.9) % 1;
  o += `<path d="M262 ${(296-st*18).toFixed(1)} Q270 ${(284-st*18).toFixed(1)} 262 ${(272-st*18).toFixed(1)}" fill="none" stroke="#868e96" stroke-width="2.4" opacity="${(1-st).toFixed(2)}"/>`;
  if (sc.label) o += drawPaperLabel(sc.label, 210, 86, lt, -2);
  return o;
}

function drawAncientWorld(sc, t, lt) {
  let o = `<rect width="960" height="540" fill="url(#skyWarm)"/><circle cx="720" cy="180" r="56" fill="#fff3bf" opacity="0.88"/>`;
  o += `<path d="M0 360 L190 230 L380 340 L590 210 L820 330 L960 270 L960 540 L0 540 Z" fill="#8c4a3e" opacity="0.65"/>`;
  o += `<path d="M0 400 Q260 365 540 398 T960 385 L960 540 L0 540 Z" fill="#5c3d2e" stroke="#141414" stroke-width="3.5"/>`;
  o += drawCharacter(360, 310, 1.34, t, lt, sc.action, sc.face, { persona: 'ancient', hoodie: true });
  if (sc.label) o += drawPaperLabel(sc.label, 210, 84, lt, -2);
  return o;
}

function drawCrowdStat(sc, t, lt) {
  let o = `<rect width="960" height="540" fill="url(#paperBg)"/>`;
  for (let i = 0; i < 12; i++) {
    const px = 420 + (i % 6) * 76, py = 188 + Math.floor(i / 6) * 124;
    const pop = back(pr(lt, 0.06 * i, 0.06 * i + 0.35));
    o += `<g transform="translate(${px},${py}) scale(${(0.55 * pop).toFixed(3)})">
      <circle cx="0" cy="-32" r="24" fill="${i === 2 ? '#ff6b6b' : '#ffffff'}" stroke="#141414" stroke-width="4"/>
      <line x1="0" y1="-8" x2="0" y2="44" stroke="#141414" stroke-width="5"/>
      <line x1="-22" y1="12" x2="22" y2="12" stroke="#141414" stroke-width="5"/>
      <line x1="0" y1="44" x2="-16" y2="82" stroke="#141414" stroke-width="5"/>
      <line x1="0" y1="44" x2="16" y2="82" stroke="#141414" stroke-width="5"/>
    </g>`;
  }
  o += drawCharacter(195, 312, 1.34, t, lt, sc.action, sc.face, { hoodie: true });
  if (sc.label) o += drawPaperLabel(sc.label, 620, 76, lt, 2);
  return o;
}

function drawSplitCompare(sc, t, lt) {
  let o = `<rect width="480" height="540" fill="#eef4fc"/><rect x="480" width="480" height="540" fill="#fdf2e9"/><line x1="480" y1="0" x2="480" y2="540" stroke="#141414" stroke-width="5"/>`;
  o += drawCharacter(235, 312, 1.30, t, lt, sc.action, sc.face, { hoodie: true });
  const cmpCo = (sc.co_persona && sc.co_persona !== 'friend_group') ? sc.co_persona : 'compare';
  o += drawCharacter(725, 312, 1.30, t + 1.1, lt, sc.co_action || 'chin_think', sc.co_face || 'thinking', { persona: cmpCo, hoodie: true });
  o += drawPaperLabel(sc.label || 'VS', 480, 76, lt, 0);
  return o;
}

function drawSocialSpotlight(sc, t, lt) {
  let o = `<rect width="960" height="540" fill="#0d101b"/><polygon points="360,0 600,0 740,540 220,540" fill="url(#spotCone)"/><ellipse cx="480" cy="442" rx="180" ry="30" fill="#ffe066" opacity="0.16"/>`;
  for (let i = 0; i < 6; i++) {
    const ex = i < 3 ? 75 + i * 70 : 695 + (i - 3) * 70, ey = 360 + (i % 2) * 32;
    o += `<circle cx="${ex}" cy="${ey}" r="4.5" fill="#ffffff" opacity="0.75"/><circle cx="${ex+16}" cy="${ey}" r="4.5" fill="#ffffff" opacity="0.75"/>`;
  }
  o += drawCharacter(480, 306, 1.40, t, lt, sc.action, sc.face, { hoodie: true });
  if (sc.label) o += drawPaperLabel(sc.label, 480, 78, lt, -2);
  return o;
}

function drawMoneyEconomy(sc, t, lt) {
  let o = `<rect width="960" height="540" fill="url(#paperBg)"/>`;
  const prog = easeOut(pr(lt, 0.1, 1.4));
  o += `<polyline points="420,390 520,340 620,360 730,240 860,150" fill="none" stroke="#2f9e44" stroke-width="6" stroke-linecap="round" stroke-linejoin="round" stroke-dasharray="700" stroke-dashoffset="${(700 * (1 - prog)).toFixed(1)}"/>`;
  o += `<line x1="400" y1="410" x2="890" y2="410" stroke="#141414" stroke-width="3"/><line x1="400" y1="120" x2="400" y2="410" stroke="#141414" stroke-width="3"/>`;
  o += drawCharacter(225, 312, 1.34, t, lt, sc.action, sc.face, { hoodie: true });
  if (sc.label) o += drawPaperLabel(sc.label, 650, 84, lt, 2);
  return o;
}

function drawStudioExplainer(sc, t, lt) {
  let o = `<rect width="960" height="540" fill="url(#paperBg)"/><line x1="0" y1="444" x2="960" y2="444" stroke="#d8d0c0" stroke-width="3"/>`;
  const wp = back(pr(lt, 0.08, 0.45));
  const txtL = String(sc.text || '').toLowerCase();
  const sid = Number(sc.scene_id || 1) + Number(sc.sub_id || 0);
  let boardInner = '';
  if (txtL.includes('?') || txtL.includes('why') || txtL.includes('wonder')) {
    const qPulse = (1 + Math.sin(t * 5) * 0.06).toFixed(3);
    boardInner = `<g transform="scale(${qPulse})"><circle cx="0" cy="-6" r="58" fill="#fff3bf" stroke="#141414" stroke-width="3.5"/><text x="0" y="18" text-anchor="middle" font-family="DejaVu Sans,sans-serif" font-weight="900" font-size="76" fill="#e63946">?</text></g>`;
  } else if (txtL.includes('sound') || txtL.includes('voice') || txtL.includes('hear') || txtL.includes('speak')) {
    for (let i = 0; i < 9; i++) {
      const bh = 22 + Math.abs(Math.sin(t * 7 + i * 0.75)) * 74;
      boardInner += `<rect x="${-124 + i * 30}" y="${(-bh/2).toFixed(1)}" width="16" height="${bh.toFixed(1)}" rx="6" fill="${i % 2 === 0 ? '#339af0' : '#ffd43b'}" stroke="#141414" stroke-width="2.4"/>`;
    }
  } else if (sid % 3 === 0) {
    const glowOp = (0.35 + 0.35 * Math.sin(t * 4.5)).toFixed(2);
    boardInner = `<circle cx="0" cy="-16" r="56" fill="#ffe066" opacity="${glowOp}"/><circle cx="0" cy="-18" r="38" fill="#ffd43b" stroke="#141414" stroke-width="3.5"/><rect x="-16" y="20" width="32" height="22" rx="4" fill="#adb5bd" stroke="#141414" stroke-width="3"/>`;
  } else if (sid % 3 === 1) {
    for (let i = 0; i < 3; i++) {
      const cy = -58 + i * 54, done = pr(lt, 0.15 + i * 0.35, 0.45 + i * 0.35);
      boardInner += `<rect x="-126" y="${cy - 14}" width="28" height="28" rx="6" fill="${done > 0.5 ? '#51cf66' : '#f1f3f5'}" stroke="#141414" stroke-width="2.8"/><line x1="-82" y1="${cy}" x2="${(-82 + 190 * Math.max(0.25, done)).toFixed(1)}" y2="${cy}" stroke="#141414" stroke-width="6" stroke-linecap="round" opacity="0.72"/>`;
    }
  } else {
    const heights = [54, 118, 86, 138], cols = ['#74c0fc', '#ff6b6b', '#ffd43b', '#51cf66'];
    for (let i = 0; i < 4; i++) {
      const h = heights[i] * easeOut(pr(lt, 0.08 * i, 0.55 + 0.08 * i));
      boardInner += `<rect x="${-118 + i * 64}" y="${(72 - h).toFixed(1)}" width="40" height="${h.toFixed(1)}" rx="5" fill="${cols[i]}" stroke="#141414" stroke-width="2.8"/>`;
    }
    boardInner += `<line x1="-140" y1="74" x2="140" y2="74" stroke="#141414" stroke-width="3"/>`;
  }
  o += `<g transform="translate(650,240) scale(${wp.toFixed(3)})" filter="url(#paperShadow)">
    <rect x="-180" y="-115" width="360" height="230" rx="10" fill="#ffffff" stroke="#141414" stroke-width="3.5"/>
    ${boardInner}
  </g>`;
  o += drawCharacter(255, 310, 1.36, t, lt, sc.action, sc.face, { hoodie: true });
  if (sc.co_persona === 'friend_group') {
    o += drawCharacter(710, 316, 1.22, t + 0.7, lt, 'awkward_wave', 'happy', { persona: 'friend', hoodie: true });
    o += drawCharacter(825, 318, 1.20, t + 1.4, lt, 'explain_gesture', 'happy', { persona: 'partner', hoodie: true });
  } else if (sc.co_persona) {
    o += drawCharacter(785, 314, 1.26, t + 0.9, lt, sc.co_action || 'chin_think', sc.co_face || 'thinking', { persona: sc.co_persona, hoodie: true });
  }
  if (sc.label) o += drawPaperLabel(sc.label, 650, 84, lt, -1.5);
  return o;
}



function _animateCustomSvg(svgStr, t) {
  if (!svgStr) return '';
  const bobY = (Math.sin(t * 4.2) * 5).toFixed(1);
  const pulseOp = (0.58 + 0.42 * Math.sin(t * 5.5)).toFixed(2);
  const blinkOp = Math.sin(t * 7) > 0 ? '1' : '0.25';
  return svgStr
    .replace(/class="anim-bob"/g, `transform="translate(0,${bobY})"`)
    .replace(/class="anim-pulse"/g, `opacity="${pulseOp}"`)
    .replace(/class="anim-blink"/g, `opacity="${blinkOp}"`);
}

function drawCustomScene(sc, t, lt) {
  const cs = sc.custom_scene || {};
  let o = _animateCustomSvg(cs.bg_svg || '<rect width="960" height="540" fill="url(#paperBg)"/>', t);
  if (cs.co_char && cs.co_char.persona) {
    o += drawCharacter(cs.co_char.x || 690, cs.co_char.y || 312, 1.26, t + 0.8, lt, cs.co_char.action || 'explain_gesture', cs.co_char.face || 'neutral', { persona: cs.co_char.persona, hoodie: true });
  }
  const hasInteract = cs.interact && cs.interact.motion && cs.interact.motion !== 'none';
  o += drawCharacter(
    cs.char_x || 300,
    cs.char_y || 310,
    cs.char_scale || 1.32,
    t,
    lt,
    hasInteract ? 'interact' : (sc.action || 'explain_gesture'),
    cs.face || sc.face || 'talking',
    { hoodie: true, inBed: !!cs.in_bed, interact: hasInteract ? cs.interact : null }
  );
  if (cs.fg_svg) o += _animateCustomSvg(cs.fg_svg, t);
  if (sc.label) o += drawPaperLabel(sc.label, 210, 82, lt, -2);
  return o;
}

function drawPhoneVoiceNote(sc, t, lt) {
  let o = `<rect width="960" height="540" fill="#eef4fb"/><rect x="0" y="428" width="960" height="112" fill="#d5e2f0" stroke="#141414" stroke-width="3"/>`;
  const pop = back(pr(lt, 0.06, 0.42)), dur = Math.max(0.8, (sc.end || 3) - (sc.start || 0)), prog = cl(lt / dur, 0, 1);
  o += `<g transform="translate(610,210) scale(${pop.toFixed(3)})" filter="url(#paperShadow)"><rect x="-195" y="-62" width="390" height="124" rx="28" fill="#1e293b" stroke="#141414" stroke-width="4"/><circle cx="-142" cy="0" r="28" fill="#38bdf8" stroke="#141414" stroke-width="3"/><polygon points="-149,-12 -149,12 -128,0" fill="#ffffff"/>`;
  for (let i = 0; i < 14; i++) {
    const bh = 14 + Math.abs(Math.sin(t * 9 + i * 0.85)) * 42;
    o += `<rect x="${-94 + i * 16}" y="${(-bh/2).toFixed(1)}" width="9" height="${bh.toFixed(1)}" rx="4" fill="${(i / 14) <= prog ? '#ffd43b' : '#64748b'}"/>`;
  }
  o += `<text x="150" y="6" text-anchor="middle" font-family="DejaVu Sans Mono,monospace" font-weight="800" font-size="16" fill="#cbd5e1">0:${String(Math.floor(1 + prog * 14)).padStart(2, '0')}</text></g>`;
  o += drawCharacter(255, 312, 1.36, t, lt, sc.action || 'voice_note_play', sc.face || 'cringe', { hoodie: true });
  if (sc.label) o += drawPaperLabel(sc.label, 610, 82, lt, 1.5);
  return o;
}

function drawSkullSoundWaves(sc, t, lt) {
  let o = `<rect width="960" height="540" fill="url(#brainBg)"/>`;
  o += `<g transform="translate(620,255)"><circle cx="0" cy="0" r="108" fill="#fde5c8" fill-opacity="0.16" stroke="#fde5c8" stroke-width="4"/><circle cx="0" cy="-8" r="82" fill="#ffffff" fill-opacity="0.14" stroke="#ffffff" stroke-width="3.5" stroke-dasharray="10 6"/><circle cx="88" cy="10" r="24" fill="#ff8fab" fill-opacity="0.35" stroke="#ff8fab" stroke-width="3.5"/><text x="0" y="-122" text-anchor="middle" font-family="DejaVu Sans,sans-serif" font-weight="900" font-size="16" fill="#ffd43b">SKULL BONE WAVES</text><text x="0" y="140" text-anchor="middle" font-family="DejaVu Sans,sans-serif" font-weight="900" font-size="16" fill="#74c0fc">OUTER AIR WAVES</text>`;
  for (let i = 0; i < 3; i++) {
    const r1 = 22 + ((t * 48 + i * 26) % 76), r2 = 30 + ((t * 62 + i * 32) % 92);
    o += `<circle cx="-18" cy="18" r="${r1.toFixed(1)}" fill="none" stroke="#ffd43b" stroke-width="3.2" opacity="${(1 - r1 / 98).toFixed(2)}"/>`;
    o += `<path d="M${(95 + r2 * 0.45).toFixed(1)} -34 Q${(120 + r2 * 0.65).toFixed(1)} 10 ${(95 + r2 * 0.45).toFixed(1)} 54" fill="none" stroke="#74c0fc" stroke-width="3.2" opacity="${(1 - r2 / 125).toFixed(2)}"/>`;
  }
  o += `</g>` + drawCharacter(255, 312, 1.34, t, lt, sc.action || 'chin_think', sc.face || 'thinking', { hoodie: true });
  if (sc.label) o += drawPaperLabel(sc.label, 255, 82, lt, -2);
  return o;
}

function drawAudioEqualizer(sc, t, lt) {
  let o = `<rect width="960" height="540" fill="#0f172a"/><g transform="translate(615,265)" filter="url(#softShadow)"><rect x="-195" y="-125" width="390" height="250" rx="18" fill="#1e293b" stroke="#38bdf8" stroke-opacity="0.45" stroke-width="3.5"/>`;
  for (let i = 0; i < 10; i++) {
    const isBass = i < 4, bh = (isBass ? 75 : 38) + Math.abs(Math.sin(t * (isBass ? 6.5 : 10) + i * 0.7)) * (isBass ? 88 : 65);
    o += `<rect x="${-164 + i * 34}" y="${(82 - bh).toFixed(1)}" width="22" height="${bh.toFixed(1)}" rx="5" fill="${isBass ? '#ffd43b' : '#38bdf8'}" stroke="#0f172a" stroke-width="2"/>`;
  }
  o += `<text x="-95" y="108" text-anchor="middle" font-family="DejaVu Sans,sans-serif" font-weight="900" font-size="14" fill="#ffd43b">DEEP BASS</text><text x="95" y="108" text-anchor="middle" font-family="DejaVu Sans,sans-serif" font-weight="900" font-size="14" fill="#38bdf8">HIGH PITCH</text></g>`;
  o += drawCharacter(245, 312, 1.34, t, lt, sc.action || 'explain_gesture', sc.face || 'happy', { hoodie: true });
  if (sc.label) o += drawPaperLabel(sc.label, 615, 76, lt, 1.5);
  return o;
}

function drawMicStudio(sc, t, lt) {
  let o = `<rect width="960" height="540" fill="#131b2e"/>`;
  const airOp = (0.55 + 0.45 * Math.sin(t * 4.5)).toFixed(2);
  o += `<g transform="translate(760,86)"><rect x="-64" y="-20" width="128" height="40" rx="8" fill="#e63946" opacity="${airOp}"/><text x="0" y="6" text-anchor="middle" font-family="DejaVu Sans,sans-serif" font-weight="900" font-size="17" fill="#ffffff">REC ●</text></g>`;
  o += drawCharacter(330, 294, 1.32, t, lt, sc.action || 'explain_gesture', sc.face || 'talking', { hoodie: true, inBed: true });
  o += `<g filter="url(#softShadow)"><rect x="120" y="352" width="720" height="24" rx="5" fill="#475569" stroke="#141414" stroke-width="3.5"/><path d="M680 352 L640 218 L535 232" fill="none" stroke="#94a3b8" stroke-width="8" stroke-linecap="round"/><rect x="506" y="216" width="34" height="58" rx="16" fill="#cbd5e1" stroke="#141414" stroke-width="3.2"/></g>`;
  if (sc.label) o += drawPaperLabel(sc.label, 220, 82, lt, -2);
  return o;
}

function drawHeadphonesMusic(sc, t, lt) {
  let o = `<rect width="960" height="540" fill="#12182b"/>`;
  o += drawCharacter(480, 310, 1.38, t, lt, sc.action || 'explain_gesture', sc.face || 'happy', { hoodie: true });
  const breath = Math.sin(t * 2.6) * 2.5;
  o += `<g transform="translate(480,${(224 + breath).toFixed(1)})"><path d="M-54 8 A54 54 0 0 1 54 8" fill="none" stroke="#ffd43b" stroke-width="8" stroke-linecap="round"/><rect x="-66" y="-8" width="20" height="38" rx="9" fill="#e63946" stroke="#141414" stroke-width="3"/><rect x="46" y="-8" width="20" height="38" rx="9" fill="#e63946" stroke="#141414" stroke-width="3"/></g>`;
  if (sc.label) o += drawPaperLabel(sc.label, 480, 76, lt, -1.5);
  return o;
}

function drawTimeClock(sc, t, lt) {
  let o = `<rect width="960" height="540" fill="url(#paperBg)"/><line x1="0" y1="432" x2="960" y2="432" stroke="#d8d0c0" stroke-width="3"/>`;
  const minAng = (t * 65) % 360, hrAng = (t * 14) % 360;
  o += `<g transform="translate(645,235)" filter="url(#paperShadow)"><circle cx="0" cy="0" r="112" fill="#ffffff" stroke="#141414" stroke-width="5"/><line x1="0" y1="0" x2="${(Math.sin(hrAng * Math.PI / 180) * 52).toFixed(1)}" y2="${(-Math.cos(hrAng * Math.PI / 180) * 52).toFixed(1)}" stroke="#141414" stroke-width="7" stroke-linecap="round"/><line x1="0" y1="0" x2="${(Math.sin(minAng * Math.PI / 180) * 78).toFixed(1)}" y2="${(-Math.cos(minAng * Math.PI / 180) * 78).toFixed(1)}" stroke="#e63946" stroke-width="4.5" stroke-linecap="round"/></g>`;
  o += drawCharacter(255, 312, 1.36, t, lt, sc.action || 'chin_think', sc.face || 'worried', { hoodie: true });
  if (sc.label) o += drawPaperLabel(sc.label, 255, 82, lt, -2);
  return o;
}

function drawBathroomSink(sc, t, lt) {
  let o = `<rect width="960" height="540" fill="#e6f4f1"/>`;
  for (let tx = 0; tx < 960; tx += 64) o += `<line x1="${tx}" y1="0" x2="${tx}" y2="390" stroke="#cce5df" stroke-width="1.6"/>`;
  for (let ty = 0; ty < 390; ty += 64) o += `<line x1="0" y1="${ty}" x2="960" y2="${ty}" stroke="#cce5df" stroke-width="1.6"/>`;
  o += `<rect x="0" y="390" width="960" height="150" fill="#c7ddd8" stroke="#141414" stroke-width="3"/>`;
  o += `<g filter="url(#softShadow)"><rect x="270" y="54" width="320" height="230" rx="16" fill="#d9f0fa" stroke="#141414" stroke-width="4"/><polygon points="300,72 350,72 290,266 280,266" fill="#ffffff" opacity="0.55"/><polygon points="370,72 394,72 334,266 314,266" fill="#ffffff" opacity="0.35"/></g>`;
  o += `<rect x="690" y="138" width="140" height="10" rx="5" fill="#868e96" stroke="#141414" stroke-width="2.6"/><rect x="712" y="148" width="96" height="130" rx="8" fill="#ff8787" stroke="#141414" stroke-width="3"/><line x1="712" y1="248" x2="808" y2="248" stroke="#ffffff" stroke-width="4" opacity="0.7"/>`;
  o += drawCharacter(425, 294, 1.32, t, lt, sc.action || 'brush_teeth', sc.face || 'neutral', { hoodie: true, inBed: true });
  const dripY = 342 + ((t * 55) % 28);
  o += `<g filter="url(#softShadow)"><rect x="190" y="346" width="540" height="28" rx="6" fill="#ffffff" stroke="#141414" stroke-width="3.5"/><rect x="220" y="374" width="480" height="166" fill="#eef4f7" stroke="#141414" stroke-width="3.5"/><path d="M560 346 L560 318 Q560 302 544 302 L528 302" fill="none" stroke="#adb5bd" stroke-width="8" stroke-linecap="round"/><path d="M560 346 L560 318 Q560 302 544 302 L528 302" fill="none" stroke="#141414" stroke-width="2.4" stroke-linecap="round"/><circle cx="526" cy="${dripY.toFixed(1)}" r="4" fill="#4dabf7"/><rect x="612" y="304" width="34" height="42" rx="5" fill="#74c0fc" stroke="#141414" stroke-width="2.8"/><line x1="624" y1="304" x2="618" y2="282" stroke="#ff6b6b" stroke-width="4" stroke-linecap="round"/></g>`;
  if (sc.label) o += drawPaperLabel(sc.label, 196, 84, lt, -2);
  return o;
}

function drawShowerRoom(sc, t, lt) {
  let o = `<rect width="960" height="540" fill="#dbeefa"/>`;
  for (let tx = 0; tx < 960; tx += 56) o += `<line x1="${tx}" y1="0" x2="${tx}" y2="430" stroke="#bddcf0" stroke-width="1.6"/>`;
  for (let ty = 0; ty < 430; ty += 56) o += `<line x1="0" y1="${ty}" x2="960" y2="${ty}" stroke="#bddcf0" stroke-width="1.6"/>`;
  o += `<rect x="0" y="430" width="960" height="110" fill="#a8cde6" stroke="#141414" stroke-width="3"/>`;
  o += `<rect x="210" y="34" width="520" height="404" rx="10" fill="#ffffff" fill-opacity="0.22" stroke="#141414" stroke-width="4"/>`;
  o += `<path d="M680 112 L592 112 Q572 112 560 128" fill="none" stroke="#868e96" stroke-width="9" stroke-linecap="round"/><path d="M542 132 L578 122 L584 138 L548 148 Z" fill="#adb5bd" stroke="#141414" stroke-width="2.8"/>`;
  for (let i = 0; i < 16; i++) {
    const sx = 548 - i * 11 + ((i % 3) * 4);
    const sy = 148 + ((t * 240 + i * 37) % 260);
    o += `<line x1="${sx.toFixed(1)}" y1="${sy.toFixed(1)}" x2="${(sx - 8).toFixed(1)}" y2="${(sy + 18).toFixed(1)}" stroke="#339af0" stroke-width="2.6" stroke-linecap="round" opacity="0.72"/>`;
  }
  o += drawCharacter(445, 314, 1.32, t, lt, sc.action || 'showering', sc.face || 'neutral', { hoodie: true });
  for (let i = 0; i < 5; i++) {
    const stx = 270 + i * 105 + Math.sin(t * 1.8 + i) * 14;
    const sty = 390 - ((t * 28 + i * 52) % 240);
    o += `<circle cx="${stx.toFixed(1)}" cy="${sty.toFixed(1)}" r="${(16 + (i % 3) * 6)}" fill="#ffffff" opacity="0.32"/>`;
  }
  if (sc.label) o += drawPaperLabel(sc.label, 196, 84, lt, -2);
  return o;
}

function drawCafeTable(sc, t, lt) {
  let o = `<rect width="960" height="540" fill="#fbf3e4"/><rect x="0" y="395" width="960" height="145" fill="#d9c2a3" stroke="#141414" stroke-width="3"/>`;
  o += `<line x1="480" y1="0" x2="480" y2="82" stroke="#141414" stroke-width="3"/><path d="M430 112 Q480 68 530 112 Z" fill="#f59f00" stroke="#141414" stroke-width="3.2"/><polygon points="432,112 528,112 640,395 320,395" fill="#ffe8a1" opacity="0.16"/>`;
  o += `<rect x="92" y="84" width="168" height="118" rx="6" fill="#2b303a" stroke="#141414" stroke-width="3.5"/><text x="176" y="122" text-anchor="middle" font-family="DejaVu Sans,sans-serif" font-weight="900" font-size="18" fill="#ffd43b">CAFE</text><line x1="118" y1="142" x2="234" y2="142" stroke="#ffffff" stroke-width="3" opacity="0.5"/><line x1="118" y1="164" x2="210" y2="164" stroke="#ffffff" stroke-width="3" opacity="0.4"/>`;
  o += drawCharacter(330, 294, 1.30, t, lt, sc.action || 'awkward_wave', sc.face || 'awkward', { hoodie: true, inBed: true });
  o += drawCharacter(670, 302, 1.30, t + 0.7, lt, 'explain_gesture', 'happy', { persona: 'stranger', hoodie: true });
  o += `<g filter="url(#softShadow)"><rect x="210" y="348" width="330" height="22" rx="6" fill="#8d5b3c" stroke="#141414" stroke-width="3.5"/><rect x="362" y="370" width="26" height="140" fill="#5c3d2e" stroke="#141414" stroke-width="3"/><ellipse cx="425" cy="342" rx="46" ry="11" fill="#ffffff" stroke="#141414" stroke-width="2.8"/><ellipse cx="425" cy="338" rx="30" ry="7" fill="#ff922b" stroke="#141414" stroke-width="2"/><rect x="284" y="312" width="28" height="36" rx="4" fill="#fffdf8" stroke="#141414" stroke-width="2.6"/></g>`;
  const st = (t * 0.9) % 1;
  o += `<path d="M294 ${(306-st*18).toFixed(1)} Q302 ${(294-st*18).toFixed(1)} 294 ${(282-st*18).toFixed(1)}" fill="none" stroke="#868e96" stroke-width="2.2" opacity="${(1-st).toFixed(2)}"/>`;
  if (sc.label) o += drawPaperLabel(sc.label, 480, 74, lt, -1.5);
  return o;
}

function drawDoorwayRoom(sc, t, lt) {
  let o = `<rect width="480" height="540" fill="#f3ede0"/><rect x="480" width="480" height="540" fill="#e8f3ef"/><rect x="0" y="408" width="960" height="132" fill="#d9cbb3" stroke="#141414" stroke-width="3"/>`;
  o += `<rect x="650" y="294" width="240" height="114" rx="4" fill="#ffffff" stroke="#141414" stroke-width="3.2"/><rect x="642" y="284" width="256" height="16" rx="3" fill="#adb5bd" stroke="#141414" stroke-width="2.8"/><rect x="756" y="122" width="124" height="162" rx="8" fill="#f1f5f9" stroke="#141414" stroke-width="3.5"/><line x1="756" y1="192" x2="880" y2="192" stroke="#141414" stroke-width="2.8"/><rect x="770" y="146" width="8" height="28" rx="3" fill="#64748b"/><rect x="770" y="208" width="8" height="36" rx="3" fill="#64748b"/>`;
  o += `<g filter="url(#softShadow)"><rect x="386" y="114" width="188" height="294" rx="4" fill="#c79e72" stroke="#141414" stroke-width="4"/><rect x="406" y="132" width="148" height="276" fill="#fffdf8" stroke="#141414" stroke-width="3"/></g>`;
  const pulseOp = (0.45 + 0.45 * Math.sin(t * 5)).toFixed(2);
  o += `<line x1="480" y1="118" x2="480" y2="416" stroke="#e63946" stroke-width="4" stroke-dasharray="10 8" opacity="${pulseOp}"/>`;
  const stepX = (sc.action === 'walking') ? (350 + easeInOut(pr(lt, 0, Math.max(0.8, (sc.end || 3) - (sc.start || 0)))) * 185) : 480;
  o += drawCharacter(stepX, 310, 1.34, t, lt, sc.action || 'chin_think', sc.face || 'thinking', { hoodie: true });
  if (sc.action === 'chin_think') {
    const qBob = Math.sin(t * 4.5) * 4;
    o += `<g transform="translate(${(stepX + 58).toFixed(1)},${(192 + qBob).toFixed(1)})"><circle cx="0" cy="0" r="20" fill="#fffdf8" stroke="#141414" stroke-width="2.8"/><text x="0" y="7" text-anchor="middle" font-family="DejaVu Sans,sans-serif" font-weight="900" font-size="24" fill="#e63946">?</text></g>`;
  }
  if (sc.label) o += drawPaperLabel(sc.label, 210, 82, lt, -2);
  return o;
}

function drawLivingRoom(sc, t, lt) {
  let o = `<rect width="960" height="540" fill="#f6f1e7"/><rect x="0" y="406" width="960" height="134" fill="#d8cbb8" stroke="#141414" stroke-width="3"/>`;
  o += `<rect x="130" y="96" width="136" height="96" rx="6" fill="#fffdf8" stroke="#141414" stroke-width="3.2"/><circle cx="198" cy="144" r="22" fill="#ffd43b" opacity="0.8"/>`;
  o += `<rect x="760" y="346" width="56" height="60" rx="6" fill="#c97a4b" stroke="#141414" stroke-width="3"/><ellipse cx="788" cy="316" rx="34" ry="38" fill="#51cf66" stroke="#141414" stroke-width="3"/>`;
  o += `<g filter="url(#softShadow)"><rect x="440" y="276" width="290" height="130" rx="18" fill="#4c6ef5" stroke="#141414" stroke-width="3.8"/><rect x="466" y="330" width="238" height="44" rx="10" fill="#748ffc" stroke="#141414" stroke-width="2.6"/></g>`;
  o += drawCharacter(310, 310, 1.34, t, lt, sc.action || 'explain_gesture', sc.face || 'neutral', { hoodie: true });
  if (sc.label) o += drawPaperLabel(sc.label, 210, 82, lt, -2);
  return o;
}

function drawStreetWalk(sc, t, lt) {
  let o = `<rect width="960" height="540" fill="#d8f0ff"/><circle cx="790" cy="108" r="42" fill="#ffe066" stroke="#141414" stroke-width="3"/>`;
  o += `<rect x="60" y="180" width="150" height="218" fill="#f8d7da" stroke="#141414" stroke-width="3.2"/><rect x="240" y="140" width="170" height="258" fill="#fff3bf" stroke="#141414" stroke-width="3.2"/><rect x="610" y="168" width="160" height="230" fill="#d3f9d8" stroke="#141414" stroke-width="3.2"/>`;
  o += `<rect x="0" y="398" width="960" height="142" fill="#ced4da" stroke="#141414" stroke-width="3.2"/><line x1="0" y1="454" x2="960" y2="454" stroke="#868e96" stroke-width="3" stroke-dasharray="28 20"/>`;
  const walkX = 280 + easeInOut(pr(lt, 0, Math.max(0.8, (sc.end || 3) - (sc.start || 0)))) * 260;
  o += drawCharacter(walkX, 310, 1.34, t, lt, sc.action || 'walking', sc.face || 'happy', { hoodie: true });
  if (sc.label) o += drawPaperLabel(sc.label, 210, 82, lt, -2);
  return o;
}

function drawCaption(sc, t) {
  const caps = sc.captions || [];
  let active = null;
  for (let i = 0; i < caps.length; i++) {
    if (t >= caps[i].start - 0.02 && t <= caps[i].end + 0.05) { active = caps[i]; break; }
  }
  if (!active || !active.text) return '';
  const txt = active.text;
  const words = txt.split(/\s+/).filter(Boolean);
  const cp = pr(t, active.start, active.end);
  const activeIdx = Math.min(words.length - 1, Math.floor(cp * words.length));
  const popSc = 0.94 + 0.06 * back(pr(t, active.start, active.start + 0.14));
  const w = Math.min(840, Math.max(220, txt.length * 12.2 + 52));
  const spans = words.map((wd, idx) =>
    `<tspan fill="${idx === activeIdx ? '#ffd43b' : '#ffffff'}" font-weight="${idx === activeIdx ? '900' : '700'}">${esc(wd)}${idx < words.length - 1 ? ' ' : ''}</tspan>`
  ).join('');
  return `<g transform="translate(480,492) scale(${popSc.toFixed(3)})">
    <rect x="${(-w/2).toFixed(1)}" y="-24" width="${w.toFixed(1)}" height="46" rx="15" fill="#0b0f19" fill-opacity="0.90" stroke="#ffffff" stroke-opacity="0.22" stroke-width="1.6"/>
    <text x="0" y="6" text-anchor="middle" font-family="DejaVu Sans,Arial,sans-serif" font-size="22">${spans}</text>
  </g>`;
}

function render(t) {
  let sc = PLAN[PLAN.length - 1] || {};
  for (let i = 0; i < PLAN.length; i++) {
    if (t >= PLAN[i].start && t < PLAN[i].end) { sc = PLAN[i]; break; }
  }
  const dur = Math.max(0.2, (sc.end || 3) - (sc.start || 0));
  const lt = Math.max(0, t - (sc.start || 0));
  const p = cl(lt / dur, 0, 1);

  let zoom = 1.0, tx = 0, ty = 0;
  if (sc.camera === 'punch_closeup') {
    zoom = 1.04 + 0.14 * easeOut(pr(lt, 0, 0.45));
    tx = (sc.env === 'bedroom_night') ? 68 * easeOut(pr(lt, 0, 0.45)) : 0;
    ty = 18 * easeOut(pr(lt, 0, 0.45));
  } else if (sc.camera === 'flashback_zoom') {
    zoom = 1.0 + 0.08 * easeInOut(p);
    tx = -16 * easeInOut(p);
  } else if (sc.camera === 'shake_cringe') {
    zoom = 1.12;
    tx = Math.sin(t * 42) * 3.5;
    ty = Math.cos(t * 38) * 2.5;
  } else if (sc.camera === 'pan_right') {
    zoom = 1.06;
    tx = 22 - 44 * easeInOut(p);
  } else if (sc.camera === 'pan_left') {
    zoom = 1.06;
    tx = -22 + 44 * easeInOut(p);
  } else if (sc.camera === 'dolly_out') {
    zoom = 1.10 - 0.10 * easeInOut(p);
  } else {
    zoom = 1.0 + 0.06 * easeInOut(p);
  }

  let body = '';
  if (sc.custom_scene && sc.custom_scene.bg_svg) body = drawCustomScene(sc, t, lt);
  else if (sc.env === 'bedroom_night') body = drawBedroom(sc, t, lt);
  else if (sc.env === 'phone_voice_note') body = drawPhoneVoiceNote(sc, t, lt);
  else if (sc.env === 'skull_sound_waves') body = drawSkullSoundWaves(sc, t, lt);
  else if (sc.env === 'audio_equalizer') body = drawAudioEqualizer(sc, t, lt);
  else if (sc.env === 'mic_studio') body = drawMicStudio(sc, t, lt);
  else if (sc.env === 'headphones_music') body = drawHeadphonesMusic(sc, t, lt);
  else if (sc.env === 'time_clock') body = drawTimeClock(sc, t, lt);
  else if (sc.env === 'bathroom_sink') body = drawBathroomSink(sc, t, lt);
  else if (sc.env === 'shower_room') body = drawShowerRoom(sc, t, lt);
  else if (sc.env === 'cafe_table') body = drawCafeTable(sc, t, lt);
  else if (sc.env === 'doorway_room') body = drawDoorwayRoom(sc, t, lt);
  else if (sc.env === 'living_room') body = drawLivingRoom(sc, t, lt);
  else if (sc.env === 'street_walk') body = drawStreetWalk(sc, t, lt);
  else if (sc.env === 'flashback_hallway') body = drawFlashbackHallway(sc, t, lt);
  else if (sc.env === 'brain_lab') body = drawBrainLab(sc, t, lt);
  else if (sc.env === 'desk_work') body = drawDeskWork(sc, t, lt);
  else if (sc.env === 'ancient_world') body = drawAncientWorld(sc, t, lt);
  else if (sc.env === 'crowd_stat') body = drawCrowdStat(sc, t, lt);
  else if (sc.env === 'split_compare') body = drawSplitCompare(sc, t, lt);
  else if (sc.env === 'social_spotlight') body = drawSocialSpotlight(sc, t, lt);
  else if (sc.env === 'money_economy') body = drawMoneyEconomy(sc, t, lt);
  else body = drawStudioExplainer(sc, t, lt);

  const cutAlpha = cl(lt / 0.18, 0, 1);
  const camTf = `translate(${(480 + tx).toFixed(1)},${(270 + ty).toFixed(1)}) scale(${zoom.toFixed(4)}) translate(-480,-270)`;
  S.innerHTML = DEFS
    + `<g transform="${camTf}" opacity="${cutAlpha.toFixed(3)}">${body}</g>`
    + drawCaption(sc, t);
}
window.render = render;
"""


def _render_chunk_worker(args_tuple: tuple[str, int, int, str]) -> str:
    plan_json, start_f, end_f, out_mp4 = args_tuple
    from playwright.sync_api import sync_playwright  # type: ignore

    html_doc = (
        '<!doctype html><html><body style="margin:0;overflow:hidden;background:#fbf8f1">'
        f'<svg id="s" width="{VIEW_W}" height="{VIEW_H}" viewBox="0 0 {VIEW_W} {VIEW_H}"></svg>'
        f'<script>window.__PLAN__={plan_json};\n{INK_ENGINE_JS}</script></body></html>'
    )
    with sync_playwright() as p:
        browser = p.chromium.launch(args=["--no-sandbox", "--disable-dev-shm-usage"])
        page = browser.new_page(viewport={"width": VIEW_W, "height": VIEW_H}, device_scale_factor=2)
        page.set_content(html_doc)
        ff = subprocess.Popen(
            [
                "ffmpeg", "-v", "error", "-y",
                "-f", "image2pipe", "-vcodec", "mjpeg", "-framerate", str(FPS), "-i", "-",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "19",
                "-pix_fmt", "yuv420p", "-an",
                out_mp4,
            ],
            stdin=subprocess.PIPE,
        )
        assert ff.stdin is not None
        for f_idx in range(start_f, end_f):
            page.evaluate(f"render({f_idx / FPS:.4f})")
            ff.stdin.write(page.screenshot(type="jpeg", quality=92))
        ff.stdin.close()
        ret = ff.wait()
        browser.close()
        if ret != 0:
            raise RuntimeError(f"FFmpeg chunk encoder failed (exit {ret}) for {out_mp4}")
    return out_mp4


def generate_procedural_pop_sfx(plan: list[dict[str, Any]], total_dur: float, out_wav: Path) -> Path:
    import numpy as np

    n_samples = max(1, int(math.ceil((total_dur + 0.5) * SAMPLE_RATE)))
    buf = np.zeros(n_samples, dtype=np.float64)
    t = np.arange(int(0.11 * SAMPLE_RATE)) / float(SAMPLE_RATE)
    pop = np.sin(2.0 * np.pi * (480.0 * t + 2100.0 * t * t)) * np.exp(-t * 36.0) * 0.16

    hit_times: list[float] = []
    for idx, sc in enumerate(plan):
        st = float(sc["start"])
        if idx > 0:
            hit_times.append(st + 0.05)
        if sc.get("label"):
            hit_times.append(st + 0.30)
        if sc.get("env") in ("memory_replay", "split_compare", "brain_lab"):
            hit_times.append(st + 0.45)

    for ht in hit_times:
        pos = int(ht * SAMPLE_RATE)
        end = min(n_samples, pos + len(pop))
        if pos >= 0 and end > pos:
            buf[pos:end] += pop[: end - pos]

    # Layer soft scene-cut whoosh & dramatic shock thud + warm subtle ambient pad
    rng = np.random.default_rng(42)
    t_all = np.arange(n_samples) / float(SAMPLE_RATE)
    pad = (
        np.sin(2.0 * np.pi * 110.0 * t_all) * 0.012
        + np.sin(2.0 * np.pi * 164.8 * t_all) * 0.008
        + np.sin(2.0 * np.pi * 220.0 * t_all) * 0.006
    )
    pad *= 0.75 + 0.25 * np.sin(2.0 * np.pi * 0.18 * t_all)
    buf += pad
    w_len = int(0.18 * SAMPLE_RATE)
    wt = np.arange(w_len) / float(SAMPLE_RATE)
    whoosh = rng.normal(0.0, 1.0, w_len) * (np.sin(np.pi * wt / 0.18) ** 2) * 0.045
    thud = np.sin(2.0 * np.pi * (115.0 * np.exp(-wt * 18.0)) * wt) * np.exp(-wt * 22.0) * 0.22
    for idx, sc in enumerate(plan):
        st = float(sc["start"])
        s0 = int(st * SAMPLE_RATE)
        if idx > 0 and 0 <= s0 and s0 + w_len < n_samples:
            buf[s0 : s0 + w_len] += whoosh
        if sc.get("action") in ("bolt_awake", "clutch_head") and 0 <= s0 and s0 + w_len < n_samples:
            buf[s0 : s0 + w_len] += thud

    buf = np.clip(buf, -0.95, 0.95)
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes((buf * 32767.0).astype("<i2").tobytes())
    return out_wav


def render_playwright_video(
    plan: list[dict[str, Any]],
    total_dur: float,
    work_dir: Path,
    out_video_only: Path,
    *,
    dry_run: bool = False,
) -> Path:
    if dry_run:
        return out_video_only

    total_frames = max(1, int(math.ceil(total_dur * FPS)))
    n_workers = min(4, max(1, os.cpu_count() or 2))
    if total_frames < 120:
        n_workers = 1

    plan_json = json.dumps(plan)
    chunk_size = math.ceil(total_frames / n_workers)
    tasks = []
    chunk_paths: list[Path] = []
    for w_i in range(n_workers):
        sf = w_i * chunk_size
        ef = min(total_frames, (w_i + 1) * chunk_size)
        if sf >= ef:
            continue
        cp = work_dir / f"chunk_{w_i:02d}.mp4"
        chunk_paths.append(cp)
        tasks.append((plan_json, sf, ef, str(cp)))

    report_progress(f"Rendering {total_frames} animated 20fps frames across {len(tasks)} CPU worker(s)")
    if len(tasks) == 1:
        _render_chunk_worker(tasks[0])
    else:
        ctx = multiprocessing.get_context("spawn")
        with ctx.Pool(processes=len(tasks)) as pool:
            pool.map(_render_chunk_worker, tasks)

    concat_txt = work_dir / "chunks_concat.txt"
    concat_txt.write_text(
        "\n".join(f"file '{p.resolve().as_posix()}'" for p in chunk_paths) + "\n",
        encoding="utf-8",
    )
    subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_txt), "-c", "copy", str(out_video_only)],
        check=True,
    )
    return out_video_only


SHORT_VIEW_W = 540
SHORT_VIEW_H = 960

SHORT_WRAPPER_JS = r"""
function drawShortCaption(sc, t) {
  const caps = sc.captions || [];
  let active = null;
  for (let i = 0; i < caps.length; i++) {
    if (t >= caps[i].start - 0.02 && t <= caps[i].end + 0.05) { active = caps[i]; break; }
  }
  if (!active || !active.text) return '';
  const words = active.text.split(/\s+/).filter(Boolean);
  if (!words.length) return '';
  const cp = pr(t, active.start, active.end);
  const activeIdx = Math.min(words.length - 1, Math.floor(cp * words.length));
  const popSc = 0.94 + 0.06 * back(pr(t, active.start, active.start + 0.14));

  // Split cleanly into 1 or 2 balanced lines so text stays well inside the 540px Shorts safe zone
  const lines = [];
  let cur = [];
  let curLen = 0;
  for (let i = 0; i < words.length; i++) {
    const wlen = words[i].length + (cur.length ? 1 : 0);
    if (cur.length && (curLen + wlen > 22) && lines.length === 0) {
      lines.push(cur);
      cur = [{ text: words[i], idx: i }];
      curLen = words[i].length;
    } else {
      cur.push({ text: words[i], idx: i });
      curLen += wlen;
    }
  }
  if (cur.length) lines.push(cur);

  const maxChars = Math.max(...lines.map(ln => ln.map(x => x.text).join(' ').length));
  const pillW = Math.min(484, Math.max(210, maxChars * 16.0 + 50));
  const pillH = lines.length === 1 ? 58 : 94;
  const baseY = lines.length === 1 ? 9 : -8;

  const textEls = lines.map((ln, li) => {
    const spans = ln.map((item, wi) =>
      `<tspan fill="${item.idx === activeIdx ? '#ffd43b' : '#ffffff'}" font-weight="${item.idx === activeIdx ? '900' : '700'}">${esc(item.text)}${wi < ln.length - 1 ? ' ' : ''}</tspan>`
    ).join('');
    return `<text x="0" y="${baseY + li * 34}" text-anchor="middle" font-family="DejaVu Sans,Arial,sans-serif" font-size="26">${spans}</text>`;
  }).join('');

  return `<g transform="translate(270,722) scale(${popSc.toFixed(3)})">
    <rect x="${(-pillW/2).toFixed(1)}" y="${(-pillH/2).toFixed(1)}" width="${pillW.toFixed(1)}" height="${pillH}" rx="20" fill="#0b0f19" fill-opacity="0.94" stroke="#ffffff" stroke-opacity="0.24" stroke-width="1.8"/>
    ${textEls}
  </g>`;
}

function renderShort(t) {
  let sc = PLAN[PLAN.length - 1] || {};
  for (let i = 0; i < PLAN.length; i++) {
    if (t >= PLAN[i].start && t < PLAN[i].end) { sc = PLAN[i]; break; }
  }
  const dur = Math.max(0.2, (sc.end || 3) - (sc.start || 0));
  const lt = Math.max(0, t - (sc.start || 0));
  const p = cl(lt / dur, 0, 1);

  let zoom = 1.0, tx = 0, ty = 0;
  if (sc.camera === 'punch_closeup') {
    zoom = 1.04 + 0.12 * easeOut(pr(lt, 0, 0.45));
    tx = (sc.env === 'bedroom_night') ? 54 * easeOut(pr(lt, 0, 0.45)) : 0;
    ty = 12 * easeOut(pr(lt, 0, 0.45));
  } else if (sc.camera === 'flashback_zoom') {
    zoom = 1.0 + 0.07 * easeInOut(p);
    tx = -14 * easeInOut(p);
  } else if (sc.camera === 'shake_cringe') {
    zoom = 1.10;
    tx = Math.sin(t * 42) * 3.0;
    ty = Math.cos(t * 38) * 2.2;
  } else if (sc.camera === 'pan_right') {
    zoom = 1.05;
    tx = 18 - 36 * easeInOut(p);
  } else if (sc.camera === 'pan_left') {
    zoom = 1.05;
    tx = -18 + 36 * easeInOut(p);
  } else {
    zoom = 1.0 + 0.05 * easeInOut(p);
  }

  let body = '';
  if (sc.custom_scene && sc.custom_scene.bg_svg) body = drawCustomScene(sc, t, lt);
  else if (sc.env === 'bedroom_night') body = drawBedroom(sc, t, lt);
  else if (sc.env === 'phone_voice_note') body = drawPhoneVoiceNote(sc, t, lt);
  else if (sc.env === 'skull_sound_waves') body = drawSkullSoundWaves(sc, t, lt);
  else if (sc.env === 'audio_equalizer') body = drawAudioEqualizer(sc, t, lt);
  else if (sc.env === 'mic_studio') body = drawMicStudio(sc, t, lt);
  else if (sc.env === 'headphones_music') body = drawHeadphonesMusic(sc, t, lt);
  else if (sc.env === 'time_clock') body = drawTimeClock(sc, t, lt);
  else if (sc.env === 'bathroom_sink') body = drawBathroomSink(sc, t, lt);
  else if (sc.env === 'shower_room') body = drawShowerRoom(sc, t, lt);
  else if (sc.env === 'cafe_table') body = drawCafeTable(sc, t, lt);
  else if (sc.env === 'doorway_room') body = drawDoorwayRoom(sc, t, lt);
  else if (sc.env === 'living_room') body = drawLivingRoom(sc, t, lt);
  else if (sc.env === 'street_walk') body = drawStreetWalk(sc, t, lt);
  else if (sc.env === 'flashback_hallway') body = drawFlashbackHallway(sc, t, lt);
  else if (sc.env === 'brain_lab') body = drawBrainLab(sc, t, lt);
  else if (sc.env === 'desk_work') body = drawDeskWork(sc, t, lt);
  else if (sc.env === 'ancient_world') body = drawAncientWorld(sc, t, lt);
  else if (sc.env === 'crowd_stat') body = drawCrowdStat(sc, t, lt);
  else if (sc.env === 'split_compare') body = drawSplitCompare(sc, t, lt);
  else if (sc.env === 'social_spotlight') body = drawSocialSpotlight(sc, t, lt);
  else if (sc.env === 'money_economy') body = drawMoneyEconomy(sc, t, lt);
  else body = drawStudioExplainer(sc, t, lt);

  const isDarkEnv = (sc.custom_scene ? !!sc.custom_scene.is_dark : (sc.env === 'bedroom_night' || sc.env === 'brain_lab' || sc.env === 'social_spotlight' || sc.env === 'skull_sound_waves' || sc.env === 'audio_equalizer' || sc.env === 'mic_studio' || sc.env === 'headphones_music'));
  const bgFill = isDarkEnv ? '#0c1324' : '#f4efe4';
  const gridCol = isDarkEnv ? '#ffffff' : '#141414';
  const gridOp = isDarkEnv ? '0.045' : '0.045';
  const borderCol = isDarkEnv ? '#38bdf8' : '#141414';
  const borderOp = isDarkEnv ? '0.35' : '0.85';
  const titleFill = isDarkEnv ? '#ffffff' : '#111827';
  const badgeBg = isDarkEnv ? '#ffd43b' : '#111827';
  const badgeFg = isDarkEnv ? '#111827' : '#ffd43b';

  const totalDur = Math.max(1.0, window.__TOTAL_DUR__ || 30.0);
  const progW = (cl(t / totalDur, 0, 1) * 540).toFixed(1);
  const hookTitle = String(window.__HOOK_TITLE__ || '').toUpperCase().trim();
  const ctaBadge = String(window.__CTA_BADGE__ || '').toUpperCase().trim();

  // Ambient subtle dot pattern + soft radial glow
  let bg = `<rect width="540" height="960" fill="${bgFill}"/>`;
  bg += `<defs>
    <pattern id="vdots" width="24" height="24" patternUnits="userSpaceOnUse">
      <circle cx="12" cy="12" r="1.2" fill="${gridCol}" fill-opacity="${gridOp}"/>
    </pattern>
    <clipPath id="vstage"><rect x="8" y="184" width="524" height="556" rx="26"/></clipPath>
  </defs>
  <rect width="540" height="960" fill="url(#vdots)"/>
  <rect x="0" y="0" width="540" height="5" fill="${gridCol}" fill-opacity="0.12"/>
  <rect x="0" y="0" width="${progW}" height="5" fill="#ffd43b"/>`;

  // Compact Top Hook Header (maximizes vertical stage height while staying inside Shorts top safe zone)
  let header = '';
  if (hookTitle) {
    const hWords = hookTitle.split(/\s+/).filter(Boolean);
    const l1 = hWords.slice(0, 3).join(' ');
    const l2 = hWords.slice(3, 6).join(' ');
    header += `<g transform="translate(270, 62)">
      <rect x="-112" y="-12" width="224" height="24" rx="12" fill="${badgeBg}"/>
      <text x="0" y="4" text-anchor="middle" font-family="DejaVu Sans,Arial,sans-serif" font-weight="900" font-size="11.5" letter-spacing="1.3" fill="${badgeFg}">THE CURIOSITY CATALOGUE</text>
    </g>`;
    if (l2) {
      header += `<text x="270" y="108" text-anchor="middle" font-family="DejaVu Sans,Arial,sans-serif" font-weight="900" font-size="27" fill="${titleFill}">${esc(l1)}</text>
                 <text x="270" y="138" text-anchor="middle" font-family="DejaVu Sans,Arial,sans-serif" font-weight="900" font-size="27" fill="#e63946">${esc(l2)}</text>`;
    } else {
      header += `<text x="270" y="120" text-anchor="middle" font-family="DejaVu Sans,Arial,sans-serif" font-weight="900" font-size="32" fill="${titleFill}">${esc(l1)}</text>`;
    }
  }

  // Dynamic per-beat chapter tag right above the tall vertical stage
  let beatTag = '';
  const bLabel = String(sc.label || '').trim().toUpperCase();
  if (bLabel) {
    const bw = Math.min(340, Math.max(130, bLabel.length * 10.2 + 34));
    const bPop = (0.92 + 0.08 * back(pr(lt, 0, 0.22))).toFixed(3);
    beatTag = `<g transform="translate(270, 162) scale(${bPop})">
      <rect x="${(-bw/2).toFixed(1)}" y="-13" width="${bw.toFixed(1)}" height="26" rx="13" fill="#e63946"/>
      <text x="0" y="4.5" text-anchor="middle" font-family="DejaVu Sans,Arial,sans-serif" font-weight="900" font-size="12.5" letter-spacing="1.0" fill="#ffffff">${esc(bLabel)}</text>
    </g>`;
  }

  // Smart per-environment camera focus: zooms in ~1.7x bigger on the character + active prop with ZERO edge clipping!
  const ENV_CAM = {
    bedroom_night:     { fx: 435, fy: 278, sc: 1.04 },
    phone_voice_note:  { fx: 455, fy: 272, sc: 0.90 },
    skull_sound_waves: { fx: 455, fy: 272, sc: 0.90 },
    audio_equalizer:   { fx: 450, fy: 272, sc: 0.90 },
    mic_studio:        { fx: 450, fy: 274, sc: 0.96 },
    headphones_music:  { fx: 480, fy: 270, sc: 1.04 },
    time_clock:        { fx: 455, fy: 274, sc: 0.92 },
    bathroom_sink:     { fx: 445, fy: 276, sc: 1.00 },
    shower_room:       { fx: 455, fy: 276, sc: 1.00 },
    cafe_table:        { fx: 465, fy: 280, sc: 0.96 },
    doorway_room:      { fx: 480, fy: 278, sc: 0.98 },
    living_room:       { fx: 460, fy: 280, sc: 0.96 },
    street_walk:       { fx: 440, fy: 280, sc: 0.98 },
    flashback_hallway: { fx: 460, fy: 278, sc: 0.98 },
    brain_lab:         { fx: 435, fy: 278, sc: 0.94 },
    desk_work:         { fx: 445, fy: 278, sc: 1.04 },
    ancient_world:     { fx: 420, fy: 285, sc: 1.04 },
    crowd_stat:        { fx: 420, fy: 280, sc: 0.88 },
    split_compare:     { fx: 480, fy: 280, sc: 0.78 },
    social_spotlight:  { fx: 480, fy: 280, sc: 1.12 },
    money_economy:     { fx: 425, fy: 280, sc: 0.90 },
    studio_explainer:  { fx: 435, fy: 280, sc: 0.92 },
  };
  const ec = (sc.custom_scene ? { fx: cl(((sc.custom_scene.char_x || 320) + ((sc.custom_scene.interact && sc.custom_scene.interact.x) || 540)) * 0.5, 360, 560), fy: 274, sc: 0.92 } : (ENV_CAM[sc.env] || { fx: 450, fy: 280, sc: 0.94 }));
  const cutAlpha = cl(lt / 0.16, 0, 1);
  const stageScale = (ec.sc * Math.min(zoom, 1.06)).toFixed(4);
  const stageTf = `translate(${(270 + tx * 0.55).toFixed(1)},${(456 + ty * 0.55).toFixed(1)}) scale(${stageScale}) translate(${(-ec.fx).toFixed(1)},${(-ec.fy).toFixed(1)})`;
  const stage = beatTag + `<g clip-path="url(#vstage)">
      <rect x="8" y="184" width="524" height="556" fill="${isDarkEnv ? '#0b1220' : '#fbf8f1'}"/>
      <g transform="${stageTf}" opacity="${cutAlpha.toFixed(3)}">${body}</g>
    </g>
    <rect x="8" y="184" width="524" height="556" rx="26" fill="none" stroke="${borderCol}" stroke-opacity="${borderOp}" stroke-width="3"/>`;

  // Subtle CTA badge only in final 3.5s, positioned below captions with zero collision
  let cta = '';
  if (ctaBadge && t >= Math.max(0, totalDur - 3.6)) {
    const cAlpha = cl((t - (totalDur - 3.6)) / 0.28, 0, 1);
    const cw = Math.min(390, Math.max(210, ctaBadge.length * 10.5 + 40));
    cta = `<g transform="translate(270, 804)" opacity="${cAlpha.toFixed(3)}">
      <rect x="${(-cw/2).toFixed(1)}" y="-18" width="${cw.toFixed(1)}" height="36" rx="18" fill="#ffd43b" stroke="#111827" stroke-width="2.2"/>
      <text x="0" y="6" text-anchor="middle" font-family="DejaVu Sans,Arial,sans-serif" font-weight="900" font-size="14" letter-spacing="0.8" fill="#111827">${esc(ctaBadge)}</text>
    </g>`;
  }

  S.innerHTML = DEFS + bg + header + stage + drawShortCaption(sc, t) + cta;
}
window.renderShort = renderShort;
"""


def _render_short_chunk_worker(args_tuple: tuple[str, int, int, str, float, str, str]) -> str:
    plan_json, start_f, end_f, out_mp4, total_dur, hook_title, cta_badge = args_tuple
    from playwright.sync_api import sync_playwright  # type: ignore

    html_doc = (
        '<!doctype html><html><body style="margin:0;overflow:hidden;background:#0c1324">'
        f'<svg id="s" width="{SHORT_VIEW_W}" height="{SHORT_VIEW_H}" viewBox="0 0 {SHORT_VIEW_W} {SHORT_VIEW_H}"></svg>'
        f'<script>window.__IS_SHORT__=true;window.__PLAN__={plan_json};'
        f'window.__TOTAL_DUR__={float(total_dur):.3f};'
        f'window.__HOOK_TITLE__={json.dumps(hook_title)};'
        f'window.__CTA_BADGE__={json.dumps(cta_badge)};\n'
        f'{INK_ENGINE_JS}\n{SHORT_WRAPPER_JS}</script></body></html>'
    )
    with sync_playwright() as p:
        browser = p.chromium.launch(args=["--no-sandbox", "--disable-dev-shm-usage"])
        page = browser.new_page(viewport={"width": SHORT_VIEW_W, "height": SHORT_VIEW_H}, device_scale_factor=2)
        page.set_content(html_doc)
        ff = subprocess.Popen(
            [
                "ffmpeg", "-v", "error", "-y",
                "-f", "image2pipe", "-vcodec", "mjpeg", "-framerate", str(FPS), "-i", "-",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "19",
                "-pix_fmt", "yuv420p", "-an",
                out_mp4,
            ],
            stdin=subprocess.PIPE,
        )
        assert ff.stdin is not None
        for f_idx in range(start_f, end_f):
            page.evaluate(f"renderShort({f_idx / FPS:.4f})")
            ff.stdin.write(page.screenshot(type="jpeg", quality=92))
        ff.stdin.close()
        ret = ff.wait()
        browser.close()
        if ret != 0:
            raise RuntimeError(f"FFmpeg vertical Short chunk encoder failed (exit {ret}) for {out_mp4}")
    return out_mp4


def render_playwright_short_video(
    plan: list[dict[str, Any]],
    total_dur: float,
    work_dir: Path,
    out_video_only: Path,
    *,
    hook_title: str = "",
    cta_badge: str = "",
    dry_run: bool = False,
) -> Path:
    if dry_run:
        return out_video_only

    work_dir.mkdir(parents=True, exist_ok=True)
    total_frames = max(1, int(math.ceil(total_dur * FPS)))
    n_workers = min(4, max(1, os.cpu_count() or 2))
    if total_frames < 120:
        n_workers = 1

    plan_json = json.dumps(plan)
    chunk_size = math.ceil(total_frames / n_workers)
    tasks = []
    chunk_paths: list[Path] = []
    for w_i in range(n_workers):
        sf = w_i * chunk_size
        ef = min(total_frames, (w_i + 1) * chunk_size)
        if sf >= ef:
            continue
        cp = work_dir / f"short_chunk_{w_i:02d}.mp4"
        chunk_paths.append(cp)
        tasks.append((plan_json, sf, ef, str(cp), float(total_dur), hook_title, cta_badge))

    report_progress(f"Rendering {total_frames} animated 1080x1920 Short frames across {len(tasks)} CPU worker(s)")
    if len(tasks) == 1:
        _render_short_chunk_worker(tasks[0])
    else:
        ctx = multiprocessing.get_context("spawn")
        with ctx.Pool(processes=len(tasks)) as pool:
            pool.map(_render_short_chunk_worker, tasks)

    concat_txt = work_dir / "short_chunks_concat.txt"
    concat_txt.write_text(
        "\n".join(f"file '{p.resolve().as_posix()}'" for p in chunk_paths) + "\n",
        encoding="utf-8",
    )
    subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_txt), "-c", "copy", str(out_video_only)],
        check=True,
    )
    return out_video_only


def mix_and_mux_final(
    video_only: Path,
    narration_wav: Path,
    sfx_wav: Path,
    input_dir: Path,
    out_mp4: Path,
    *,
    dry_run: bool = False,
) -> Path:
    if dry_run:
        return out_mp4

    bed = None
    for cand in (
        input_dir / "assets" / "sfx" / "ambient_bed.wav",
        Path(__file__).resolve().parent.parent / "assets" / "sfx" / "ambient_bed.wav",
    ):
        if cand.exists() and cand.stat().st_size > 1024:
            bed = cand
            break

    cmd = ["ffmpeg", "-y", "-i", str(video_only), "-i", str(narration_wav), "-i", str(sfx_wav)]
    if bed:
        cmd += ["-stream_loop", "-1", "-i", str(bed)]
        flt = "[1:a]volume=1.0[n];[2:a]volume=0.85[s];[3:a]volume=-22dB[b];[n][s][b]amix=inputs=3:duration=first:normalize=0[a]"
    else:
        flt = "[1:a]volume=1.0[n];[2:a]volume=0.85[s];[n][s]amix=inputs=2:duration=first:normalize=0[a]"

    cmd += [
        "-filter_complex", flt,
        "-map", "0:v:0", "-map", "[a]",
        "-c:v", "copy",
        "-c:a", "aac", "-b:a", "192k",
        "-movflags", "+faststart",
        "-shortest",
        str(out_mp4),
    ]
    subprocess.run(cmd, check=True)
    return out_mp4


def send_gh_dispatch_callback(
    *,
    status: str,
    slug: str,
    schedule: str,
    max_scenes: str,
    source_run_id: str,
    gh_repo: str,
    meta: dict[str, Any] | None = None,
    error_msg: str = "",
    dry_run: bool = False,
) -> bool:
    if dry_run or str(os.environ.get("SKIP_GH_CALLBACK", "")).strip() == "1":
        return False
    repo = str(gh_repo or os.environ.get("GH_REPO") or "thecuriositycatalogue-cyber/curiosity-catalogue-pipeline").strip()
    token = resolve_secret("GH_DISPATCH_TOKEN", meta)
    if not token:
        print("Warning: GH_DISPATCH_TOKEN not set; skipping GitHub callback.", file=sys.stderr, flush=True)
        return False
    payload = {
        "event_type": "kaggle_render_complete",
        "client_payload": {
            "status": "success" if status == "success" else "failed",
            "slug": str(slug or "").strip(),
            "schedule": str(schedule or "false").strip().lower(),
            "max_scenes": str(max_scenes or "").strip(),
            "source_run_id": str(source_run_id or "").strip(),
            "kernel_ref": "shivendradudhepatil/curiosity-render-worker",
            "error": str(error_msg or "")[:300],
        },
    }
    try:
        req = urllib.request.Request(
            f"https://api.github.com/repos/{repo}/dispatches",
            data=json.dumps(payload).encode("utf-8"),
            method="POST",
            headers={
                "Accept": "application/vnd.github+json",
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
                "User-Agent": "curiosity-kaggle-cpu-worker/3.0",
                "X-GitHub-Api-Version": "2022-11-28",
            },
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            print(f"Sent callback 'kaggle_render_complete' (status={status}, http={getattr(resp, 'status', 204)}).", flush=True)
            return True
    except Exception as exc:
        print(f"Warning: callback failed ({type(exc).__name__}: {exc})", file=sys.stderr, flush=True)
        return False



def write_captions_ass(plan: list[dict[str, Any]], out_ass: Path) -> Path:
    def _fmt(sec: float) -> str:
        s = max(0.0, float(sec))
        h, m = int(s // 3600), int((s % 3600) // 60)
        return f"{h}:{m:02d}:{(s - h * 3600 - m * 60):05.2f}"
    lines = [
        "[Script Info]", "ScriptType: v4.00+", "PlayResX: 1920", "PlayResY: 1080", "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        "Style: Default,DejaVu Sans,54,&H00FFFFFF,&H003BD4FF,&H00141414,&H80000000,-1,0,0,0,100,100,0,0,1,3,1,2,40,40,60,1", "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    for sc in plan:
        for c in (sc.get("captions") or [{"text": sc.get("text", ""), "start": sc.get("start", 0.0), "end": sc.get("end", 1.0)}]):
            txt = str(c.get("text") or "").replace("\n", " ").strip()
            if txt:
                lines.append(f"Dialogue: 0,{_fmt(c['start'])},{_fmt(c['end'])},Default,,0,0,0,,{txt}")
    out_ass.parent.mkdir(parents=True, exist_ok=True)
    out_ass.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_ass


def main() -> int:
    parser = argparse.ArgumentParser(description="100% CPU Playwright 20fps Ink Explainer Worker.")
    parser.add_argument("--input-dir", type=Path, default=Path("/kaggle/input/curiosity-job-input"))
    parser.add_argument("--output-dir", type=Path, default=Path("/kaggle/working"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    job = load_job_meta(args.input_dir)
    meta, scenes = load_scenes_plan(args.input_dir)

    ntfy_topic = str(job.get("ntfy_topic") or meta.get("ntfy_topic") or os.environ.get("NTFY_TOPIC") or "").strip()
    set_progress_context(topic=ntfy_topic, dry_run=args.dry_run)

    job_slug = str(job.get("slug") or meta.get("slug") or "episode").strip()
    job_schedule = str(job.get("schedule") or meta.get("schedule") or "false").strip()
    job_max_scenes = str(job.get("max_scenes") or meta.get("max_scenes") or "").strip()
    job_source_run_id = str(job.get("source_run_id") or meta.get("source_run_id") or "").strip()
    job_gh_repo = str(job.get("gh_repo") or meta.get("gh_repo") or "").strip()

    if job_max_scenes.isdigit() and int(job_max_scenes) > 0:
        scenes = scenes[: int(job_max_scenes)]

    hf_tok = resolve_secret("HF_TOKEN", job or meta)
    if hf_tok and not os.environ.get("HF_TOKEN"):
        os.environ["HF_TOKEN"] = hf_tok

    callback_status = "failed"
    callback_error = ""
    try:
        report_progress(f"20fps Playwright CPU Worker started for {job_slug} ({len(scenes)} scenes)")
        ensure_cpu_deps(dry_run=args.dry_run)

        timings_path = args.output_dir / "orpheus_line_timings.json"
        narration_wav = synthesize_audio_chatterbox_cpu(
            scenes,
            args.output_dir / "master_audio_chatterbox.wav",
            input_dir=args.input_dir,
            timings_out=timings_path,
            dry_run=args.dry_run,
        )
        timings = json.loads(timings_path.read_text(encoding="utf-8")) if timings_path.exists() else []
        plan = build_director_plan(scenes, timings)
        write_captions_ass(plan, args.output_dir / "captions.ass")
        total_dur = max(1.5, float(plan[-1]["end"]) if plan else 3.0)

        work_dir = args.output_dir / "pw_render"
        work_dir.mkdir(parents=True, exist_ok=True)
        sfx_wav = generate_procedural_pop_sfx(plan, total_dur, work_dir / "sfx.wav")
        video_only = render_playwright_video(plan, total_dur, work_dir, work_dir / "video_20fps.mp4", dry_run=args.dry_run)

        final_mp4 = mix_and_mux_final(
            video_only,
            narration_wav,
            sfx_wav,
            args.input_dir,
            args.output_dir / "final_1080p.mp4",
            dry_run=args.dry_run,
        )
        report_progress(f"Finish: {final_mp4.name} ready ({len(scenes)} animated 20fps scenes, {total_dur:.1f}s)")
        callback_status = "success"
        return 0
    except Exception as exc:
        callback_status = "failed"
        callback_error = f"{type(exc).__name__}: {str(exc)[:240]}"
        report_progress(f"ERROR: {callback_error}")
        raise
    finally:
        send_gh_dispatch_callback(
            status=callback_status,
            slug=job_slug,
            schedule=job_schedule,
            max_scenes=job_max_scenes,
            source_run_id=job_source_run_id,
            gh_repo=job_gh_repo,
            meta=job or meta,
            error_msg=callback_error,
            dry_run=args.dry_run,
        )


if __name__ == "__main__":
    raise SystemExit(main())