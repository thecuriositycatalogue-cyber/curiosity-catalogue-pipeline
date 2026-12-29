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