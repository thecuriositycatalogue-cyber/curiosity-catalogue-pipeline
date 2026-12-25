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

FPS = 20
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
    if dry_run:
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


def synthesize_audio_chatterbox_cpu(
    scenes: list[dict[str, Any]],
    out_wav: Path,
    *,
    input_dir: Path,
    timings_out: Path,
    dry_run: bool = False,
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

    seg_dir = out_wav.parent / "tts_segments"
    seg_dir.mkdir(parents=True, exist_ok=True)
    timings: list[dict[str, Any]] = []
    concat_files: list[Path] = []
    cursor = 0.0
    sr = int(getattr(model, "sr", SAMPLE_RATE))

    for idx, sc in enumerate(scenes, start=1):
        sid = int(sc.get("scene_id") or sc.get("beat_id") or idx)
        raw_text = str(sc.get("narration_text") or sc.get("text") or "").strip()
        tts_text = normalize_chatterbox_text(raw_text)
        clean_text = strip_emotion_tags_for_captions(raw_text)
        seg_wav = seg_dir / f"line_{sid:03d}.wav"

        if not tts_text:
            _write_silence_wav(seg_wav, 2.2, sample_rate=sr)
        else:
            kwargs: dict[str, Any] = {}
            if voice_ref:
                kwargs["audio_prompt_path"] = voice_ref
            with torch.inference_mode():
                wav_tensor = model.generate(tts_text, **kwargs)
            if wav_tensor.dim() == 1:
                wav_tensor = wav_tensor.unsqueeze(0)
            wav_cpu = wav_tensor.detach().cpu().float()
            pad_samples = int(sr * 0.20)
            padded = torch.cat([wav_cpu, torch.zeros((wav_cpu.shape[0], pad_samples))], dim=1)
            torchaudio.save(str(seg_wav), padded, sr)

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
    af_chain = (
        "highpass=f=85,"
        "acompressor=threshold=-18dB:ratio=3:attack=8:release=120:makeup=2,"
        "equalizer=f=3200:t=q:w=1.2:g=2.5,"
        "loudnorm=I=-16:TP=-1.5:LRA=9"
    )
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(raw_master),
            "-af", af_chain,
            "-c:a", "pcm_s16le", "-ar", str(SAMPLE_RATE), "-ac", "1",
            str(out_wav),
        ],
        check=True,
    )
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


def build_director_plan(scenes: list[dict[str, Any]], timings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    plan: list[dict[str, Any]] = []
    for idx, (sc, tm) in enumerate(zip(scenes, timings)):
        text = str(tm.get("text") or sc.get("narration_text") or "").strip()
        blob = " ".join([
            text,
            str(sc.get("visual_prompt") or ""),
            str(sc.get("prompt") or ""),
            str(sc.get("overlay_text") or ""),
            str(sc.get("environment") or ""),
        ]).lower()

        if any(k in blob for k in ("2:14", "two fourteen", "midnight", "3 am", "2 am", "in bed", "bedroom", "pillow", "pitch black", "falling asleep", "insomnia", "sleep")):
            env = "bedroom_night"
        elif any(k in blob for k in ("ancient", "caveman", "savanna", "tribe", "hunter", "50,000", "20,000", "10,000", "ice age", "prehistoric", "campfire", "mammoth", "evolution", "ancestor")):
            env = "ancient_world"
        elif any(k in blob for k in ("replay", "memory", "memories", "flashback", "awkward wave", "remember", "embarrassing", "cringe", "five years ago")):
            env = "memory_replay"
        elif any(k in blob for k in ("brain", "neuron", "amygdala", "prefrontal", "dopamine", "cortisol", "neuroscience", "hippocampus", "subconscious", "disorder", "adhd")):
            env = "brain_lab"
        elif any(k in blob for k in ("vs", "versus", "myth", "reality", "compare", "instead of", "difference between", "today", "wrong")):
            env = "split_compare"
        elif any(k in blob for k in ("one in", "percent", "%", "everyone", "population", "crowd", "thousand", "million", "studies")):
            env = "crowd_stat"
        elif any(k in blob for k in ("spotlight", "watching", "judging", "party", "room full", "social", "stranger", "audience")):
            env = "social_spotlight"
        elif any(k in blob for k in ("desk", "laptop", "office", "email", "study", "homework", "deadline", "work", "browser", "tabs", "coffee")):
            env = "desk_work"
        elif any(k in blob for k in ("money", "dollar", "cost", "price", "economy", "chart", "graph", "profit", "stat")):
            env = "money_economy"
        else:
            env = "studio_explainer"

        if any(k in blob for k in ("cringe", "awkward", "embarrass", "shame", "regret")):
            mood = "cringe"
        elif any(k in blob for k in ("shock", "suddenly", "terrified", "alarm", "panic", "gasp", "insane", "pitch black", "2:14", "two fourteen")):
            mood = "shocked"
        elif any(k in blob for k in ("stress", "overwhelm", "anxious", "worry", "tired")):
            mood = "stressed"
        elif any(k in blob for k in ("celebrat", "win", "relief", "happy", "finally", "solved", "calm")):
            mood = "happy"
        elif any(k in blob for k in ("smug", "secret", "clever", "trick", "plan")):
            mood = "smug"
        else:
            mood = ("curious", "neutral", "curious", "smug")[idx % 4]

        words = text.split()
        chunks: list[dict[str, Any]] = []
        if words:
            raw_chunks: list[str] = []
            w_i = 0
            while w_i < len(words):
                sz = len(words) - w_i if (len(words) - w_i <= 5) else 4
                raw_chunks.append(" ".join(words[w_i : w_i + sz]))
                w_i += sz
            total_c = max(1, sum(len(c) for c in raw_chunks))
            st = float(tm["start_sec"])
            en = float(tm["end_sec"])
            dur = max(0.3, en - st)
            cur = st
            for c_i, ch in enumerate(raw_chunks):
                ce = en if c_i == len(raw_chunks) - 1 else cur + dur * (len(ch) / total_c)
                chunks.append({"s": round(cur, 3), "e": round(ce, 3), "t": ch})
                cur = ce

        plan.append({
            "id": idx,
            "start": float(tm["start_sec"]),
            "end": float(tm["end_sec"]),
            "dur": float(tm["duration_sec"]),
            "env": env,
            "mood": mood,
            "label": _extract_label(sc, text),
            "chunks": chunks,
        })
    return plan


INK_ENGINE_JS = r"""
const S = Math.sin, C = Math.cos;
const cl = x => Math.max(0, Math.min(1, x));
const ease = x => 1 - Math.pow(1 - cl(x), 3);
const easeIO = x => { x = cl(x); return x < 0.5 ? 4*x*x*x : 1 - Math.pow(-2*x + 2, 3)/2; };
const back = x => { x = cl(x); return 1 + 2.7 * Math.pow(x - 1, 3) + 1.7 * Math.pow(x - 1, 2); };

const INK = '#141414';
const g = (x, y, sc, body, o=1, r=0) =>
  `<g transform="translate(${x.toFixed(1)} ${y.toFixed(1)}) rotate(${r.toFixed(1)}) scale(${Math.max(sc, 0.001).toFixed(3)})" opacity="${cl(o).toFixed(3)}">${body}</g>`;
const p = (d, f='none', st='none', w=0, e='') =>
  `<path d="${d}" fill="${f}" stroke="${st}" stroke-width="${w}" stroke-linecap="round" stroke-linejoin="round" ${e}/>`;
const ci = (x, y, r, f, e='') => `<circle cx="${x}" cy="${y}" r="${r}" fill="${f}" ${e}/>`;
const el = (x, y, a, b, f, e='') => `<ellipse cx="${x}" cy="${y}" rx="${a}" ry="${b}" fill="${f}" ${e}/>`;
const rc = (x, y, w, h, rx, f, e='') => `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${rx}" fill="${f}" ${e}/>`;
const tx = (x, y, str, sz, f=INK, e='') =>
  `<text x="${x}" y="${y}" font-family="DejaVu Sans, FreeSans, sans-serif" font-size="${sz}" font-weight="800" text-anchor="middle" fill="${f}" ${e}>${str}</text>`;

function esc(str) {
  return String(str || '').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
}

function paperBox(t, at, x, y, text, tilt=-1.5, redCircle=false) {
  if (!text || t < at) return '';
  const sc = back((t - at) / 0.35);
  const w = Math.max(170, Math.min(440, text.length * 14 + 44));
  let body = rc(-w/2 + 4, -24 + 4, w, 48, 5, 'rgba(20,20,20,0.14)')
           + rc(-w/2, -24, w, 48, 5, '#ffffff', `stroke="${INK}" stroke-width="3.5"`)
           + tx(0, 8, esc(text), 21, INK);
  if (redCircle && t > at + 0.35) {
    const draw = ease((t - at - 0.35) / 0.55);
    body += `<ellipse cx="0" cy="0" rx="${w/2 + 12}" ry="31" fill="none" stroke="#e63946" stroke-width="4.5" stroke-linecap="round" pathLength="100" stroke-dasharray="${(draw*100).toFixed(1)} 100"/>`;
  }
  return g(x, y, sc, body, 1, tilt);
}

function stickman(t, mood='curious', pose='idle', facing=1, outfit='none') {
  const f = facing >= 0 ? 1 : -1;
  const breath = S(t * 2.8) * 2.5;
  const shiver = pose === 'shiver' ? S(t * 36) * 2.5 : 0;
  const blink = (t % 3.1) < 0.11;
  const headY = -205 + breath;
  const shY = -148 + breath;
  const hipY = -75;
  const lean = (mood === 'cringe' || mood === 'shocked') ? -8 * f : (pose === 'point' ? 7 * f : 0);

  let s = '';
  if (pose !== 'bed') s += el(0, 4, 48, 9, 'rgba(20,20,20,0.14)');

  if (pose !== 'bed') {
    const walk = pose === 'walk' ? S(t * 9) * 20 : 0;
    const legCol = outfit === 'hoodie' ? '#3a6690' : INK;
    const legW = outfit === 'hoodie' ? 11 : 6.5;
    s += p(`M0 ${hipY} Q${-18+walk*0.5} -38 ${-24+walk} 0`, 'none', legCol, legW);
    s += p(`M0 ${hipY} Q${18-walk*0.5} -38 ${24-walk} 0`, 'none', legCol, legW);
    if (outfit === 'hoodie') {
      s += el(-26+walk, 2, 13, 6, '#ffffff', `stroke="${INK}" stroke-width="3"`);
      s += el(26-walk, 2, 13, 6, '#ffffff', `stroke="${INK}" stroke-width="3"`);
    }
  }

  if (outfit === 'hoodie') {
    s += p(`M${lean-24} ${shY+4} L${lean+24} ${shY+4} L22 ${hipY+6} L-22 ${hipY+6} Z`, '#4a7fb5', INK, 4);
    s += p(`M${lean-8} ${shY+6} L${lean-8} ${shY+28} M${lean+8} ${shY+6} L${lean+8} ${shY+28}`, 'none', INK, 2.5);
  } else if (outfit === 'cave') {
    s += p(`M${lean-22} ${shY+4} L${lean+22} ${shY+4} L28 ${hipY+8} L-28 ${hipY+8} Z`, '#8b5e3c', INK, 4);
  } else {
    s += p(`M0 ${hipY} Q${lean*0.4} ${(hipY+shY)/2} ${lean} ${shY}`, 'none', INK, 6.5);
  }

  const armW = outfit === 'hoodie' ? 9.5 : 6;
  const armCol = outfit === 'hoodie' ? '#4a7fb5' : INK;
  const sx = lean, sy = shY + 10;
  if (pose === 'wave') {
    const wx = sx + 64 * f + S(t * 11) * 14 * f;
    const wy = headY - 22 + C(t * 11) * 6;
    s += p(`M${sx} ${sy} Q${sx-32*f} ${sy+34} ${sx-26*f} ${sy+68}`, 'none', armCol, armW);
    s += p(`M${sx} ${sy} Q${sx+45*f} ${sy-10} ${wx} ${wy}`, 'none', armCol, armW);
    s += p(`M${wx+14*f} ${wy-12} Q${wx+24*f} ${wy} ${wx+12*f} ${wy+14}`, 'none', '#e63946', 3.5, `opacity="${(0.5+0.5*S(t*14)).toFixed(2)}"`);
  } else if (pose === 'cringe') {
    const j = S(t * 22) * 2;
    s += p(`M${sx} ${sy} Q${sx-44} ${sy-6} ${sx-24+j} ${headY+12}`, 'none', armCol, armW);
    s += p(`M${sx} ${sy} Q${sx+44} ${sy-6} ${sx+24-j} ${headY+12}`, 'none', armCol, armW);
  } else if (pose === 'point') {
    const pt = S(t * 4.5) * 4;
    s += p(`M${sx} ${sy} Q${sx-34*f} ${sy+28} ${sx-10*f} ${hipY-12}`, 'none', armCol, armW);
    s += p(`M${sx} ${sy} L${sx+84*f} ${sy-14+pt}`, 'none', armCol, armW);
    s += p(`M${sx+84*f} ${sy-14+pt} L${sx+102*f} ${sy-22+pt}`, 'none', '#2563eb', 5);
  } else if (pose === 'shiver') {
    s += p(`M${sx} ${sy} Q${sx-30} ${sy+28} ${sx+16} ${sy+22}`, 'none', armCol, armW);
    s += p(`M${sx} ${sy} Q${sx+30} ${sy+28} ${sx-16} ${sy+22}`, 'none', armCol, armW);
  } else if (pose === 'bed') {
    s += p(`M${sx} ${sy} Q${sx-38} ${sy+22} ${sx-48} ${hipY-8}`, 'none', armCol, armW);
    s += p(`M${sx} ${sy} Q${sx+38} ${sy+22} ${sx+48} ${hipY-8}`, 'none', armCol, armW);
  } else if (pose === 'celebrate') {
    const bnc = S(t * 8) * 8;
    s += p(`M${sx} ${sy} Q${sx-38} ${sy-25} ${sx-60} ${headY-36+bnc}`, 'none', armCol, armW);
    s += p(`M${sx} ${sy} Q${sx+38} ${sy-25} ${sx+60} ${headY-36-bnc}`, 'none', armCol, armW);
  } else {
    const sw = S(t * 2.5) * 4;
    s += p(`M${sx} ${sy} Q${sx-36} ${sy+30} ${sx-32} ${sy+68+sw}`, 'none', armCol, armW);
    s += p(`M${sx} ${sy} Q${sx+38} ${sy+26} ${sx+50} ${sy+48-sw}`, 'none', armCol, armW);
  }

  const hx = lean + shiver, hy = headY, r = 44;
  s += ci(hx, hy, r, '#ffffff', `stroke="${INK}" stroke-width="5.5"`);
  s += p(`M${hx+14} ${hy+r-4} A${r-3} ${r-3} 0 0 0 ${hx+r-4} ${hy-10} A${r+4} ${r+4} 0 0 1 ${hx+14} ${hy+r-4}Z`, '#dce5f0', 'none', 0, 'opacity="0.65"');

  const dart = (mood === 'cringe' || mood === 'shocked') ? S(t * 3.5) * 4.5 : (f * 3);
  const lx = hx - 14 + dart, rx = hx + 14 + dart, ey = hy - 4, my = hy + 16;

  if (mood === 'shocked') {
    s += ci(lx, ey, 7.5, '#ffffff', `stroke="${INK}" stroke-width="3"`) + ci(lx + dart*0.3, ey, 2.8, INK);
    s += ci(rx, ey, 7.5, '#ffffff', `stroke="${INK}" stroke-width="3"`) + ci(rx + dart*0.3, ey, 2.8, INK);
    s += el(hx + dart*0.4, my + 2, 7, 9 + S(t*12)*1.5, INK);
    for (let k = -2; k <= 2; k++) {
      if (k === 0) continue;
      const a = (-90 + k * 24) * Math.PI / 180;
      const pulse = 52 + S(t * 14 + k) * 5;
      s += p(`M${(hx+C(a)*pulse).toFixed(1)} ${(hy+S(a)*pulse).toFixed(1)} L${(hx+C(a)*(pulse+14)).toFixed(1)} ${(hy+S(a)*(pulse+14)).toFixed(1)}`, 'none', '#e63946', 4);
    }
  } else if (mood === 'cringe') {
    s += el(lx - 7, ey + 10, 9, 4.5, '#e63946', 'opacity="0.35"') + el(rx + 7, ey + 10, 9, 4.5, '#e63946', 'opacity="0.35"');
    s += p(`M${lx-6} ${ey-6} L${lx+5} ${ey} L${lx-6} ${ey+6}`, 'none', INK, 3.8);
    s += p(`M${rx+6} ${ey-6} L${rx-5} ${ey} L${rx+6} ${ey+6}`, 'none', INK, 3.8);
    s += p(`M${hx-13} ${my} Q${hx-6} ${my-6} ${hx} ${my} T${hx+13} ${my}`, 'none', INK, 3.5);
    const swY = hy - 22 + ((t * 18) % 26);
    s += p(`M${hx+34} ${swY-8} Q${hx+41} ${swY+3} ${hx+34} ${swY+8} Q${hx+27} ${swY+3} ${hx+34} ${swY-8}Z`, '#7dd3fc', INK, 2.2);
  } else if (mood === 'smug') {
    s += p(`M${lx-7} ${ey-3} L${lx+7} ${ey-1} M${rx-7} ${ey-1} L${rx+7} ${ey-3}`, 'none', INK, 3.2);
    s += ci(lx+2, ey+2, 3.5, INK) + ci(rx+2, ey+2, 3.5, INK);
    s += p(`M${hx-10} ${my} Q${hx+4} ${my+8} ${hx+16} ${my-4}`, 'none', INK, 3.5);
  } else if (mood === 'happy') {
    s += p(`M${lx-7} ${ey+2} Q${lx} ${ey-8} ${lx+7} ${ey+2} M${rx-7} ${ey+2} Q${rx} ${ey-8} ${rx+7} ${ey+2}`, 'none', INK, 3.8);
    s += p(`M${hx-14} ${my-2} Q${hx} ${my+13} ${hx+14} ${my-2}`, 'none', INK, 3.8);
  } else if (mood === 'stressed') {
    s += p(`M${lx-8} ${ey-12} L${lx+6} ${ey-6} M${rx+8} ${ey-12} L${rx-6} ${ey-6}`, 'none', INK, 3.2);
    s += ci(lx, ey, 4, INK) + ci(rx, ey, 4, INK);
    s += p(`M${hx-12} ${my+4} Q${hx} ${my-6} ${hx+12} ${my+4}`, 'none', INK, 3.5);
    s += g(hx, hy - 62, 0.85, p('M-18 0 C-24 -16 -4 -22 2 -8 C10 -24 28 -14 18 4 C26 14 -10 16 -18 0', 'none', '#e63946', 3.5), 1, S(t*12)*10);
  } else {
    if (blink) {
      s += p(`M${lx-6} ${ey} L${lx+6} ${ey} M${rx-6} ${ey} L${rx+6} ${ey}`, 'none', INK, 3.5);
    } else {
      s += ci(lx, ey, 4.5, INK) + ci(rx, ey, 4.5, INK);
    }
    s += p(`M${hx-10} ${my} Q${hx+2} ${my+7} ${hx+12} ${my}`, 'none', INK, 3.5);
    if (mood === 'curious') {
      s += g(hx + 46*f, hy - 34 + S(t*4)*4, 1, tx(0, 0, '?', 36, '#e63946', `stroke="${INK}" stroke-width="1.5"`));
    }
  }
  return s;
}

function drawScene(sc, t) {
  const env = sc.env, dur = Math.max(1.5, sc.dur);
  let world = '';
  let camX = 0, camY = 0, camZ = 1.0;

  if (env === 'bedroom_night') {
    const punch = easeIO((t - dur * 0.35) / (dur * 0.45));
    camZ = 1.0 + 0.28 * punch;
    camX = -45 * punch;
    camY = 25 * punch;

    const blinkColon = Math.floor(t * 2) % 2 === 0 ? ':' : ' ';
    const clockTxt = (sc.label && sc.label.includes(':')) ? sc.label.replace(':', blinkColon) : `2${blinkColon}14 AM`;
    world += rc(0, 0, 960, 540, 0, '#182238')
           + rc(0, 415, 960, 125, 0, '#111827')
           + p('M0 415 H960', 'none', INK, 5)
           + rc(650, 55, 220, 190, 10, '#0b1120', `stroke="${INK}" stroke-width="6"`)
           + p('M650 55 L420 430 L580 430 L870 245 Z', '#fef08a', 'none', 0, `opacity="${(0.06+0.02*S(t*2)).toFixed(3)}"`)
           + ci(805, 112, 28, '#fef08a') + ci(818, 104, 24, '#0b1120')
           + ci(700, 100, 2.5 + S(t*4)*1, '#fff') + ci(745, 84, 2 + C(t*5)*1, '#fff') + ci(690, 165, 2, '#fff')
           + p('M760 55 V245 M650 150 H870', 'none', INK, 5)
           + rc(210, 195, 340, 225, 14, '#795548', `stroke="${INK}" stroke-width="6"`)
           + rc(245, 232, 270, 120, 20, '#e2e8f0', `stroke="${INK}" stroke-width="5"`)
           + g(380, 465, 1.08, stickman(t, 'shocked', 'bed', 1, 'none'))
           + rc(195, 345, 370, 110, 22, '#5b9bd5', `stroke="${INK}" stroke-width="6"`)
           + p('M195 374 Q380 356 565 374', 'none', '#ffffff', 6)
           + rc(605, 315, 175, 115, 10, '#8d6e63', `stroke="${INK}" stroke-width="5.5"`)
           + p('M605 372 H780', 'none', INK, 4.5) + ci(692, 344, 5, '#fde68a', `stroke="${INK}" stroke-width="2.5"`)
           + p('M705 240 L755 240 L768 286 L692 286 Z', '#fde047', INK, 4.5)
           + rc(724, 286, 12, 29, 2, '#cbd5e1', `stroke="${INK}" stroke-width="4"`)
           + rc(616, 272, 92, 44, 8, '#0f172a', `stroke="${INK}" stroke-width="4"`)
           + tx(662, 302, clockTxt, 17, '#ef4444');
  } else if (env === 'memory_replay') {
    camZ = 1.0 + 0.06 * ease(t / dur);
    world += rc(0, 0, 960, 540, 0, '#fbf8f1')
           + rc(0, 430, 960, 110, 0, '#f0e7d5')
           + p('M0 430 H960', 'none', INK, 4.5)
           + g(235, 430, 1.12, stickman(t, 'cringe', 'cringe', 1, 'none'));
    if (t > 0.2) world += g(340, 240, back((t-0.2)/0.3), ci(0, 0, 11, '#fff', `stroke="${INK}" stroke-width="4"`));
    if (t > 0.35) world += g(378, 205, back((t-0.35)/0.3), ci(0, 0, 17, '#fff', `stroke="${INK}" stroke-width="4"`));
    if (t > 0.45) {
      const bsc = back((t - 0.45) / 0.42);
      const inner = rc(-230, -155, 460, 310, 34, '#fef2f2', `stroke="${INK}" stroke-width="5.5" stroke-dasharray="14 8"`)
                  + rc(-205, -135, 132, 32, 16, '#e63946', `stroke="${INK}" stroke-width="3"`)
                  + tx(-139, -113, '● REPLAY HD', 14, '#ffffff')
                  + p('M-195 118 H195', 'none', INK, 3.5)
                  + g(-68, 118, 0.72, stickman(t, 'cringe', 'wave', 1, 'none'))
                  + g(88, 118, 0.68, stickman(t, 'curious', 'idle', -1, 'none'));
      world += g(650, 225, bsc, inner);
    }
  } else if (env === 'brain_lab') {
    camZ = 1.0 + 0.08 * ease(t / dur);
    const draw = ease((t - 0.5) / 1.1);
    const pulse = 1 + 0.04 * S(t * 7);
    world += rc(0, 0, 960, 540, 0, '#f3f7fb')
           + rc(0, 430, 960, 110, 0, '#e2ecf5')
           + p('M0 430 H960', 'none', INK, 4.5)
           + g(265, 430, 1.12, stickman(t, sc.mood, 'point', 1, 'none'));
    const bx = 650, by = 225;
    const brain = rc(-175, -145, 350, 290, 12, '#ffffff', `stroke="${INK}" stroke-width="5"`)
                + g(0, 5, pulse,
                    p('M-85 30 C-125 25 -130 -45 -80 -65 C-70 -115 -5 -120 10 -88 C45 -122 112 -102 108 -48 C142 -22 130 48 78 48 C60 72 -10 72 -30 52 C-60 68 -92 55 -85 30Z', '#f7a8b8', INK, 5.5)
                  + p('M-68 -18 Q-32 -48 -8 -15 T48 -28', 'none', INK, 4, `pathLength="100" stroke-dasharray="${(draw*100).toFixed(1)} 100"`)
                  + p('M-55 18 Q-12 -5 22 20 T82 8', 'none', INK, 4, `pathLength="100" stroke-dasharray="${(draw*100).toFixed(1)} 100"`))
                + g(-115, -90, 0.8 + 0.25*S(t*10), p('M0 -22 L18 -18 L8 2 L28 0 L-4 28 L4 6 L-14 8 Z', '#f4c430', INK, 3))
                + g(118, -80, 0.8 + 0.25*C(t*10), p('M0 -22 L18 -18 L8 2 L28 0 L-4 28 L4 6 L-14 8 Z', '#e63946', INK, 3));
    world += g(bx, by, back(t / 0.4), brain);
  } else if (env === 'ancient_world') {
    camX = -25 * ease(t / dur);
    camZ = 1.03 + 0.05 * ease(t / dur);
    const fl = S(t * 14) * 6;
    world += rc(0, 0, 960, 540, 0, '#dbeafe')
           + ci(790, 105, 48, '#fde047', `stroke="${INK}" stroke-width="4.5"`)
           + p('M0 365 Q220 295 480 355 T960 335 L960 540 L0 540 Z', '#e5cba8', INK, 4.5)
           + p('M0 420 Q320 395 640 425 T960 412 L960 540 L0 540 Z', '#d4a373', INK, 5)
           + el(680, 440, 72, 13, 'rgba(20,20,20,0.16)')
           + p('M635 442 L725 422 M635 422 L725 442', 'none', '#5d4037', 12)
           + p(`M680 ${332+fl} Q722 380 704 428 Q680 438 656 428 Q638 380 680 ${332+fl}Z`, '#ef4444', INK, 4.5)
           + p(`M680 ${366+fl*0.6} Q702 396 692 425 Q680 432 668 425 Q658 396 680 ${366+fl*0.6}Z`, '#facc15', 'none', 0)
           + g(340, 432, 1.1, stickman(t, sc.mood, 'shiver', 1, 'hoodie'));
  } else if (env === 'split_compare') {
    const div = ease(t / 0.45);
    world += rc(0, 0, 480, 540, 0, '#fef2f2')
           + rc(480, 0, 480, 540, 0, '#ecfdf5')
           + p('M0 430 H960', 'none', INK, 4.5)
           + p(`M480 0 V${(540*div).toFixed(1)}`, 'none', INK, 6, 'stroke-dasharray="16 10"')
           + g(240, 430, 1.02, stickman(t, 'stressed', 'cringe', 1, 'none'))
           + g(720, 430, 1.02, stickman(t, 'happy', 'celebrate', -1, 'none'));
    if (t > 0.3) world += g(240, 115, back((t-0.3)/0.35), ci(0,0,36,'#e63946',`stroke="${INK}" stroke-width="5"`)+p('M-16 -16 L16 16 M16 -16 L-16 16','none','#fff',8));
    if (t > 0.65) world += g(720, 115, back((t-0.65)/0.35), ci(0,0,36,'#52b788',`stroke="${INK}" stroke-width="5"`)+p('M-18 2 L-4 16 L20 -14','none','#fff',8));
  } else if (env === 'crowd_stat') {
    camZ = 1.0 + 0.06 * ease(t / dur);
    world += rc(0, 0, 960, 540, 0, '#ffffff');
    const highlight = new Set([4, 15, 28, 37]);
    let idx = 0;
    for (let row = 0; row < 4; row++) {
      for (let col = 0; col < 11; col++) {
        idx++;
        const cx = 80 + col * 80 + (row % 2) * 20;
        const cy = 125 + row * 95;
        const isHi = highlight.has(idx) && t > 0.7;
        const bob = isHi ? S(t * 10 + idx) * 6 : S(t * 2 + idx) * 1.5;
        const colFill = isHi ? '#f97316' : '#ffffff';
        const popS = back((t - idx * 0.012) / 0.25);
        const mini = ci(0, -32, 13, colFill, `stroke="${INK}" stroke-width="3"`)
                   + p('M0 -19 V6 M0 -12 L-11 2 M0 -12 L11 2 M0 6 L-9 26 M0 6 L9 26', 'none', INK, 3);
        world += g(cx, cy + bob, popS, mini);
      }
    }
  } else if (env === 'desk_work') {
    camZ = 1.0 + 0.08 * ease(t / dur);
    world += rc(0, 0, 960, 540, 0, '#f5e6d3')
           + p('M0 390 L960 445 L960 540 L0 540 Z', '#e2c29d', INK, 4.5)
           + rc(30, 40, 155, 250, 8, '#bae6fd', `stroke="${INK}" stroke-width="5.5"`)
           + p('M30 165 H185', 'none', INK, 4.5)
           + g(565, 425, 1.05, stickman(t, sc.mood, 'idle', -1, 'none'))
           + p('M240 310 L760 340 L720 455 L210 420 Z', '#a47148', INK, 5.5)
           + p('M360 215 L525 225 L545 322 L385 312 Z', '#94a3b8', INK, 5)
           + p('M375 228 L514 236 L530 308 L396 300 Z', '#e0f2fe', INK, 3)
           + rc(610, 275, 38, 44, 6, '#ffffff', `stroke="${INK}" stroke-width="4"`)
           + p(`M622 ${266 - (t*16)%18} Q616 250 624 238`, 'none', '#94a3b8', 3, 'opacity="0.7"')
           + p(`M636 ${266 - ((t+0.5)*16)%18} Q642 250 634 238`, 'none', '#94a3b8', 3, 'opacity="0.7"');
  } else if (env === 'money_economy') {
    world += rc(0, 0, 960, 540, 0, '#fbf8f1')
           + rc(0, 430, 960, 110, 0, '#f0e7d5')
           + p('M0 430 H960', 'none', INK, 4.5)
           + g(255, 430, 1.1, stickman(t, 'curious', 'point', 1, 'none'))
           + rc(470, 95, 400, 275, 14, '#ffffff', `stroke="${INK}" stroke-width="5.5"`);
    const bars = [[520, 75, '#8ecae6'], [600, 130, '#f4c430'], [680, 180, '#52b788'], [760, 225, '#e63946']];
    bars.forEach(([bx, bh, col], k) => {
      const h = bh * ease((t - 0.25 - k * 0.18) / 0.45);
      world += rc(bx, 340 - h, 56, Math.max(2, h), 5, col, `stroke="${INK}" stroke-width="4"`);
    });
    world += p('M500 340 H840', 'none', INK, 5);
  } else if (env === 'social_spotlight') {
    const sway = S(t * 1.8) * 18;
    world += rc(0, 0, 960, 540, 0, '#cbd5e1')
           + p(`M${480+sway} 0 L280 480 L680 480 Z`, '#fef9c3', 'none', 0, 'opacity="0.65"')
           + rc(0, 430, 960, 110, 0, '#94a3b8')
           + p('M0 430 H960', 'none', INK, 4.5)
           + g(175, 415, 0.82, stickman(t, 'curious', 'idle', 1, 'none'))
           + g(785, 415, 0.82, stickman(t, 'curious', 'idle', -1, 'none'))
           + g(480, 442, 1.15, stickman(t, sc.mood, 'cringe', 1, 'none'));
  } else {
    camZ = 1.0 + 0.05 * ease(t / dur);
    world += rc(0, 0, 960, 540, 0, '#fbf8f1')
           + rc(0, 430, 960, 110, 0, '#f0e7d5')
           + p('M0 430 H960', 'none', INK, 4.5)
           + g(290, 430, 1.14, stickman(t, sc.mood, 'point', 1, 'none'));
    const propS = back((t - 0.25) / 0.4);
    const bulb = [0,45,90,135,180,225,270,315].map(a =>
      g(0, -15, 1, p('M0 -56 L0 -78', 'none', '#f4c430', 6), 1, a + t * 28)
    ).join('')
      + ci(0, -15, 44, '#f4c430', `stroke="${INK}" stroke-width="5.5"`)
      + rc(-20, 26, 40, 24, 6, '#cbd5e1', `stroke="${INK}" stroke-width="4.5"`);
    world += g(665, 240 + S(t * 2.5) * 6, propS, bulb);
  }

  const txX = 480 * (1 - camZ) + camX;
  const txY = 270 * (1 - camZ) + camY;
  let out = `<g transform="translate(${txX.toFixed(1)} ${txY.toFixed(1)}) scale(${camZ.toFixed(4)})">${world}</g>`;

  if (sc.label) {
    out += paperBox(t, 0.3, 210, 58, sc.label, -1.8, env === 'memory_replay' || env === 'brain_lab');
  }
  return out;
}

function render(T) {
  const scenes = window.__PLAN__ || [];
  if (!scenes.length) return '';
  let i = 0;
  while (i < scenes.length - 1 && T >= scenes[i].end) i++;
  const sc = scenes[i];
  const localT = Math.max(0, T - sc.start);
  let html = drawScene(sc, localT);

  const fade = cl(localT / 0.25);
  if (i > 0 && fade < 1) {
    const prev = scenes[i - 1];
    html = drawScene(prev, T - prev.start) + `<g opacity="${fade.toFixed(3)}">${html}</g>`;
  }

  let cap = '';
  for (const ch of (sc.chunks || [])) {
    if (T >= ch.s && T <= ch.e + 0.08) { cap = ch.t; break; }
  }
  if (cap) {
    const w = Math.max(220, Math.min(820, cap.length * 16.5 + 48));
    html += rc(480 - w/2, 468, w, 48, 24, 'rgba(20,20,20,0.84)')
          + tx(480, 500, esc(cap), 24, '#ffffff');
  }

  if (typeof document !== 'undefined') {
    document.getElementById('s').innerHTML = html;
  }
  return html;
}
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
        flt = "[1:a]volume=1.0[n];[2:a]volume=0.85[s];[3:a]volume=-26dB[b];[n][s][b]amix=inputs=3:duration=first:normalize=0[a]"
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
    if dry_run:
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
        total_dur = max(1.5, float(plan[-1]["end"]) if plan else 3.0)
        ass_lines = [
            "[Script Info]", "ScriptType: v4.00+", "PlayResX: 1920", "PlayResY: 1080", "",
            "[V4+ Styles]",
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
            "Style: Default,DejaVu Sans,60,&H00FFFFFF,&H0000FFFF,&H00141414,&H80000000,-1,0,0,0,100,100,0,0,1,5,2,2,90,90,68,1", "",
            "[Events]", "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
        ]
        def _at(sec: float) -> str:
            sec = max(0.0, float(sec))
            h, r = divmod(int(sec), 3600)
            m, s = divmod(r, 60)
            cs = min(99, int(round((sec - int(sec)) * 100)))
            return f"{h}:{m:02d}:{s:02d}.{cs:02d}"
        for sc in plan:
            for ch in sc.get("chunks") or []:
                txt = str(ch.get("t") or "").replace("{", "(").replace("}", ")")
                if txt:
                    ass_lines.append(f"Dialogue: 0,{_at(ch['s'])},{_at(ch['e'])},Default,,0,0,0,,{txt}")
        (args.output_dir / "captions.ass").write_text("\n".join(ass_lines) + "\n", encoding="utf-8")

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
