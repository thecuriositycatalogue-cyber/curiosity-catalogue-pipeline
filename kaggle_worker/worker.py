#!/usr/bin/env python3
"""100% CPU Ink Explainer 2D Stickman Render Worker for The Curiosity Catalogue.

Runs on Kaggle CPU (enable_gpu: false, $0 cost, instant startup):
1. Installs chatterbox-tts + cairosvg safely with --no-deps --prefer-binary
   so Kaggle's preinstalled torch/transformers are never broken.
2. Synthesizes expressive narration with Chatterbox-Turbo on CPU (preserving
   [chuckle], [laugh], [sigh], [cough] tags) + broadcast FFmpeg mastering.
3. Generates exact per-scene timings and crisp ASS captions.
4. Renders every scene in a locked Ink Explainer (@Inkexplainer96) 2D Stickman
   vector style with 10 rich procedural environments, 10 expressive hero poses,
   contextual props, 3-frame hand-drawn line boil, and smooth camera motion.
5. Mixes subtle ambient bed + scene-cut SFX and fires the GitHub Actions
   `kaggle_render_complete` callback to trigger `finish_upload.yml`.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import importlib.util
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import urllib.request
import wave
from pathlib import Path
from typing import Any

DEFAULT_FPS = 30
CANVAS_W = 1920
CANVAS_H = 1080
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
    """Install Chatterbox-Turbo + CairoSVG on CPU without touching Kaggle's torch/transformers."""
    if dry_run:
        return
    need_chatterbox = importlib.util.find_spec("chatterbox") is None
    need_cairo = importlib.util.find_spec("cairosvg") is None
    if not need_chatterbox and not need_cairo:
        return

    report_progress("Startup: installing chatterbox-tts & cairosvg (CPU safe mode)")
    if need_cairo:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "--prefer-binary", "cairosvg", "pillow"],
            check=False,
        )
    if need_chatterbox:
        subprocess.run(
            [
                sys.executable, "-m", "pip", "install", "-q",
                "--no-deps", "--prefer-binary",
                "chatterbox-tts",
            ],
            check=True,
        )
        sub_deps = [
            "conformer",
            "s3tokenizer",
            "resemble-perth",
            "pyloudnorm",
            "omegaconf",
            "antlr4-python3-runtime==4.9.3",
            "onnx",
            "onnxruntime",
            "diffusers",
            "safetensors",
            "einops",
            "librosa",
            "soundfile",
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
    """Synthesize per-scene narration with Chatterbox-Turbo on CPU + broadcast mastering."""
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    if dry_run:
        timings = []
        cursor = 0.0
        for idx, sc in enumerate(scenes, start=1):
            sid = int(sc.get("scene_id") or sc.get("beat_id") or idx)
            txt = strip_emotion_tags_for_captions(sc.get("narration_text") or sc.get("text") or f"Scene {sid}")
            dur = max(2.2, len(txt.split()) * 0.36)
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
            _write_silence_wav(seg_wav, 2.5, sample_rate=sr)
        else:
            kwargs: dict[str, Any] = {}
            if voice_ref:
                kwargs["audio_prompt_path"] = voice_ref
            with torch.inference_mode():
                wav_tensor = model.generate(tts_text, **kwargs)
            if wav_tensor.dim() == 1:
                wav_tensor = wav_tensor.unsqueeze(0)
            wav_cpu = wav_tensor.detach().cpu().float()
            pad_samples = int(sr * 0.22)
            padded = torch.cat([wav_cpu, torch.zeros((wav_cpu.shape[0], pad_samples))], dim=1)
            torchaudio.save(str(seg_wav), padded, sr)

        dur = max(1.2, _get_wav_duration(seg_wav))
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


def _fmt_ass_time(sec: float) -> str:
    sec = max(0.0, sec)
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = int(sec % 60)
    cs = min(99, int(round((sec - int(sec)) * 100)))
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def write_ass_captions(timings: list[dict[str, Any]], out_ass: Path) -> Path:
    header = """[Script Info]
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,DejaVu Sans,60,&H00FFFFFF,&H0000FFFF,&H00141414,&H80000000,-1,0,0,0,100,100,0,0,1,5,2,2,90,90,68,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = [header.rstrip()]
    for item in timings:
        txt = strip_emotion_tags_for_captions(item.get("text") or "")
        if not txt:
            continue
        words = txt.split()
        start = float(item["start_sec"])
        end = float(item["end_sec"])
        dur = max(0.3, end - start)

        chunks: list[str] = []
        i = 0
        while i < len(words):
            chunk_size = len(words) - i if (len(words) - i <= 5) else 4
            chunks.append(" ".join(words[i : i + chunk_size]))
            i += chunk_size

        total_chars = max(1, sum(len(c) for c in chunks))
        cur = start
        for c_idx, chunk in enumerate(chunks):
            frac = len(chunk) / total_chars
            c_end = end if c_idx == len(chunks) - 1 else min(end, cur + dur * frac)
            safe_chunk = chunk.replace("{", "(").replace("}", ")")
            lines.append(
                f"Dialogue: 0,{_fmt_ass_time(cur)},{_fmt_ass_time(c_end)},Default,,0,0,0,,{safe_chunk}"
            )
            cur = c_end

    out_ass.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_ass


# =============================================================================
# INK EXPLAINER (@Inkexplainer96) 2D VECTOR SCENE ENGINE (100% CPU, 1920x1080)
# =============================================================================

INK = "#141414"
WHITE = "#FFFFFF"
CREAM = "#FBF8F1"
ACCENT_RED = "#E63946"
ACCENT_GOLD = "#F4C430"
ACCENT_MINT = "#52B788"
ACCENT_PINK = "#F7A8B8"
ACCENT_SKY = "#8ECAE6"
ACCENT_NAVY = "#1B243A"


def _scene_text_blob(scene: dict[str, Any]) -> str:
    parts = [
        str(scene.get("narration_text") or ""),
        str(scene.get("text") or ""),
        str(scene.get("visual_prompt") or ""),
        str(scene.get("prompt") or ""),
        str(scene.get("overlay_text") or ""),
        str(scene.get("environment") or ""),
        str(scene.get("pose") or ""),
        str(scene.get("emotion") or ""),
    ]
    return " ".join(parts).lower()


def classify_scene(scene: dict[str, Any], scene_idx: int) -> dict[str, str]:
    """Deterministically map ANY script line to an Ink Explainer environment, pose, prop, and SFX."""
    blob = _scene_text_blob(scene)

    explicit_env = str(scene.get("environment") or "").strip().lower()
    if explicit_env in {
        "bedroom_night", "memory_replay", "brain_lab", "ancient_world",
        "desk_work", "social_spotlight", "split_compare", "money_economy",
        "body_health", "studio_explainer",
    }:
        env = explicit_env
    elif any(k in blob for k in ("2:14", "midnight", "3 am", "2 am", "in bed", "bedroom", "pillow", "pitch black", "falling asleep", "insomnia", "waking up", "sleep", "nightmare")):
        env = "bedroom_night"
    elif any(k in blob for k in ("ancient", "caveman", "savanna", "tribe", "hunter", "gatherer", "50,000", "10,000", "prehistoric", "stone age", "campfire", "mammoth", "predator", "evolution", "ancestor", "viking", "medieval")):
        env = "ancient_world"
    elif any(k in blob for k in ("replay", "memory", "memories", "flashback", "awkward wave", "remember", "embarrassing", "cringe", "old photo", "back in high school")):
        env = "memory_replay"
    elif any(k in blob for k in ("brain", "neuron", "amygdala", "prefrontal", "dopamine", "cortisol", "mind", "neuroscience", "hippocampus", "subconscious", "thought")):
        env = "brain_lab"
    elif any(k in blob for k in ("vs", "versus", "myth", "reality", "compare", "instead of", "difference between", "on one hand", "wrong", "right way")):
        env = "split_compare"
    elif any(k in blob for k in ("crowd", "everyone", "watching", "spotlight", "judging", "party", "room full", "social", "stranger", "audience", "stage")):
        env = "social_spotlight"
    elif any(k in blob for k in ("desk", "laptop", "office", "email", "study", "homework", "deadline", "work", "computer", "screen", "coffee")):
        env = "desk_work"
    elif any(k in blob for k in ("money", "dollar", "cost", "price", "economy", "billion", "million", "percent", "%", "chart", "graph", "profit", "stat")):
        env = "money_economy"
    elif any(k in blob for k in ("heart", "blood", "body", "muscle", "dna", "gene", "cell", "immune", "lungs", "stress hormone", "adrenaline")):
        env = "body_health"
    else:
        env = "studio_explainer"

    if env == "bedroom_night":
        pose = "awake_in_bed"
    elif any(k in blob for k in ("cringe", "awkward", "embarrass", "shame", "regret", "humiliat")):
        pose = "cringe"
    elif any(k in blob for k in ("shock", "suddenly", "terrified", "alarm", "panic", "insane", "gasp", "explode")):
        pose = "shocked"
    elif any(k in blob for k in ("stress", "overwhelm", "anxious", "anxiety", "worry", "tired", "exhausted", "burnout")):
        pose = "stressed"
    elif any(k in blob for k in ("celebrat", "win", "success", "relief", "happy", "finally", "solved", "good news", "free")):
        pose = "celebrating"
    elif any(k in blob for k in ("think", "wonder", "why", "question", "curious", "what if", "imagine", "theory")):
        pose = "thinking" if scene_idx % 2 == 0 else "curious"
    elif any(k in blob for k in ("wave", "hello", "greet")):
        pose = "waving"
    elif any(k in blob for k in ("because", "here is", "actually", "study", "fact", "turns out", "reason", "means")):
        pose = "pointing"
    else:
        pose = ("pointing", "curious", "thinking", "neutral")[scene_idx % 4]

    if any(k in blob for k in ("time", "clock", "hour", "minute", "years", "age", "wait")):
        prop = "clock"
    elif any(k in blob for k in ("phone", "scroll", "notification", "text", "app", "screen")):
        prop = "phone"
    elif any(k in blob for k in ("sound", "voice", "loud", "hear", "shout", "music", "say")):
        prop = "megaphone"
    elif any(k in blob for k in ("search", "clue", "detail", "research", "study", "discover", "scientist")):
        prop = "magnifier"
    elif any(k in blob for k in ("protect", "shield", "safe", "survive", "defense", "danger")):
        prop = "shield"
    elif any(k in blob for k in ("book", "history", "story", "record", "read", "write")):
        prop = "book"
    else:
        prop = ("lightbulb", "arrow", "question_board", "clock")[scene_idx % 4]

    if pose in ("shocked", "cringe"):
        sfx = "scratch.wav"
    elif pose == "celebrating" or prop == "lightbulb":
        sfx = "ding.wav"
    elif env in ("split_compare", "memory_replay"):
        sfx = "whoosh.wav"
    else:
        sfx = "pop.wav"

    clock_label = ""
    overlay = str(scene.get("overlay_text") or "").strip()
    m_time = re.search(r"\b(\d{1,2}:\d{2}\s*(?:AM|PM)?)\b", overlay + " " + str(scene.get("narration_text") or ""), re.I)
    if m_time:
        clock_label = m_time.group(1).upper()
    elif "two fourteen" in blob:
        clock_label = "2:14 AM"
    elif "three am" in blob or "3 am" in blob:
        clock_label = "3:00 AM"

    return {
        "env": env,
        "pose": pose,
        "prop": prop,
        "sfx": sfx,
        "clock_label": clock_label,
        "overlay_text": overlay,
    }


def _j(rng: random.Random, val: float, amp: float = 2.2) -> str:
    return f"{val + rng.uniform(-amp, amp):.1f}"


def _draw_stickman(
    cx: float,
    feet_y: float,
    *,
    scale: float = 1.0,
    pose: str = "neutral",
    facing: int = 1,
    rng: random.Random,
    dark_bg: bool = False,
) -> str:
    s = scale
    sw = max(6.0, 10.5 * s)
    head_r = 74.0 * s
    torso_len = 175.0 * s
    leg_len = 185.0 * s
    hip_y = feet_y - leg_len
    shoulder_y = hip_y - torso_len
    head_cy = shoulder_y - head_r - 6 * s
    f = 1 if facing >= 0 else -1

    stroke = INK
    head_fill = WHITE
    shadow_fill = "rgba(0,0,0,0.28)" if dark_bg else "rgba(20,20,20,0.12)"
    parts: list[str] = []

    if pose != "awake_in_bed":
        parts.append(
            f'<ellipse cx="{cx:.1f}" cy="{feet_y + 8 * s:.1f}" rx="{95 * s:.1f}" ry="{18 * s:.1f}" fill="{shadow_fill}"/>'
        )
        if pose == "celebrating":
            l_foot, r_foot = (cx - 72 * s, feet_y - 18 * s), (cx + 72 * s, feet_y - 18 * s)
            l_knee, r_knee = (cx - 48 * s, hip_y + 92 * s), (cx + 48 * s, hip_y + 92 * s)
        elif pose in ("cringe", "stressed"):
            l_foot, r_foot = (cx - 42 * s, feet_y), (cx + 42 * s, feet_y)
            l_knee, r_knee = (cx - 56 * s, hip_y + 95 * s), (cx + 56 * s, hip_y + 95 * s)
        else:
            l_foot, r_foot = (cx - 58 * s, feet_y), (cx + 58 * s, feet_y)
            l_knee, r_knee = (cx - 32 * s, hip_y + 94 * s), (cx + 32 * s, hip_y + 94 * s)

        parts.append(
            f'<path d="M {_j(rng, cx)},{_j(rng, hip_y)} Q {_j(rng, l_knee[0])},{_j(rng, l_knee[1])} {_j(rng, l_foot[0])},{_j(rng, l_foot[1])}" '
            f'fill="none" stroke="{stroke}" stroke-width="{sw:.1f}" stroke-linecap="round"/>'
        )
        parts.append(
            f'<path d="M {_j(rng, cx)},{_j(rng, hip_y)} Q {_j(rng, r_knee[0])},{_j(rng, r_knee[1])} {_j(rng, r_foot[0])},{_j(rng, r_foot[1])}" '
            f'fill="none" stroke="{stroke}" stroke-width="{sw:.1f}" stroke-linecap="round"/>'
        )

    lean = -16 * s * f if pose in ("cringe", "shocked") else (12 * s * f if pose in ("pointing", "curious") else 0.0)
    top_x = cx + lean
    parts.append(
        f'<path d="M {_j(rng, cx)},{_j(rng, hip_y)} Q {_j(rng, cx + lean * 0.4)},{_j(rng, (hip_y + shoulder_y) / 2)} {_j(rng, top_x)},{_j(rng, shoulder_y)}" '
        f'fill="none" stroke="{stroke}" stroke-width="{sw:.1f}" stroke-linecap="round"/>'
    )

    sh_x, sh_y = top_x, shoulder_y + 18 * s
    if pose == "shocked":
        la = f"M {_j(rng, sh_x)},{_j(rng, sh_y)} Q {_j(rng, sh_x - 105*s)},{_j(rng, sh_y + 10*s)} {_j(rng, sh_x - 86*s)},{_j(rng, head_cy + 10*s)}"
        ra = f"M {_j(rng, sh_x)},{_j(rng, sh_y)} Q {_j(rng, sh_x + 105*s)},{_j(rng, sh_y + 10*s)} {_j(rng, sh_x + 86*s)},{_j(rng, head_cy + 10*s)}"
    elif pose == "cringe":
        la = f"M {_j(rng, sh_x)},{_j(rng, sh_y)} Q {_j(rng, sh_x - 85*s)},{_j(rng, sh_y - 10*s)} {_j(rng, top_x - 42*s)},{_j(rng, head_cy + 26*s)}"
        ra = f"M {_j(rng, sh_x)},{_j(rng, sh_y)} Q {_j(rng, sh_x + 85*s)},{_j(rng, sh_y - 10*s)} {_j(rng, top_x + 42*s)},{_j(rng, head_cy + 26*s)}"
    elif pose == "stressed":
        la = f"M {_j(rng, sh_x)},{_j(rng, sh_y)} Q {_j(rng, sh_x - 110*s)},{_j(rng, head_cy + 20*s)} {_j(rng, top_x - 56*s)},{_j(rng, head_cy - 52*s)}"
        ra = f"M {_j(rng, sh_x)},{_j(rng, sh_y)} Q {_j(rng, sh_x + 110*s)},{_j(rng, head_cy + 20*s)} {_j(rng, top_x + 56*s)},{_j(rng, head_cy - 52*s)}"
    elif pose == "celebrating":
        la = f"M {_j(rng, sh_x)},{_j(rng, sh_y)} Q {_j(rng, sh_x - 75*s)},{_j(rng, sh_y - 50*s)} {_j(rng, sh_x - 125*s)},{_j(rng, head_cy - 85*s)}"
        ra = f"M {_j(rng, sh_x)},{_j(rng, sh_y)} Q {_j(rng, sh_x + 75*s)},{_j(rng, sh_y - 50*s)} {_j(rng, sh_x + 125*s)},{_j(rng, head_cy - 85*s)}"
    elif pose == "pointing":
        la = f"M {_j(rng, sh_x)},{_j(rng, sh_y)} Q {_j(rng, sh_x - 75*s*f)},{_j(rng, sh_y + 55*s)} {_j(rng, cx - 18*s*f)},{_j(rng, hip_y - 25*s)}"
        ra = f"M {_j(rng, sh_x)},{_j(rng, sh_y)} L {_j(rng, sh_x + 165*s*f)},{_j(rng, sh_y - 22*s)}"
    elif pose == "thinking":
        la = f"M {_j(rng, sh_x)},{_j(rng, sh_y)} Q {_j(rng, sh_x - 55*s*f)},{_j(rng, sh_y + 70*s)} {_j(rng, sh_x + 35*s*f)},{_j(rng, sh_y + 72*s)}"
        ra = f"M {_j(rng, sh_x)},{_j(rng, sh_y)} Q {_j(rng, sh_x + 78*s*f)},{_j(rng, sh_y + 45*s)} {_j(rng, top_x + 24*s*f)},{_j(rng, head_cy + 62*s)}"
    elif pose == "waving":
        la = f"M {_j(rng, sh_x)},{_j(rng, sh_y)} Q {_j(rng, sh_x - 55*s)},{_j(rng, sh_y + 70*s)} {_j(rng, sh_x - 45*s)},{_j(rng, sh_y + 135*s)}"
        ra = f"M {_j(rng, sh_x)},{_j(rng, sh_y)} Q {_j(rng, sh_x + 85*s)},{_j(rng, sh_y - 30*s)} {_j(rng, sh_x + 125*s)},{_j(rng, head_cy - 55*s)}"
        wx, wy = sh_x + 148 * s, head_cy - 70 * s
        parts.append(
            f'<path d="M {wx:.1f},{wy:.1f} Q {wx + 18*s:.1f},{wy + 20*s:.1f} {wx + 4*s:.1f},{wy + 42*s:.1f}" '
            f'fill="none" stroke="{ACCENT_RED}" stroke-width="{5.5*s:.1f}" stroke-linecap="round"/>'
        )
    elif pose == "awake_in_bed":
        la = f"M {_j(rng, sh_x)},{_j(rng, sh_y)} Q {_j(rng, sh_x - 75*s)},{_j(rng, sh_y + 40*s)} {_j(rng, sh_x - 95*s)},{_j(rng, hip_y - 30*s)}"
        ra = f"M {_j(rng, sh_x)},{_j(rng, sh_y)} Q {_j(rng, sh_x + 75*s)},{_j(rng, sh_y + 40*s)} {_j(rng, sh_x + 95*s)},{_j(rng, hip_y - 30*s)}"
    else:
        la = f"M {_j(rng, sh_x)},{_j(rng, sh_y)} Q {_j(rng, sh_x - 68*s)},{_j(rng, sh_y + 55*s)} {_j(rng, sh_x - 62*s)},{_j(rng, sh_y + 132*s)}"
        ra = f"M {_j(rng, sh_x)},{_j(rng, sh_y)} Q {_j(rng, sh_x + 78*s)},{_j(rng, sh_y + 35*s)} {_j(rng, sh_x + 115*s)},{_j(rng, sh_y + 72*s)}"

    parts.append(f'<path d="{la}" fill="none" stroke="{stroke}" stroke-width="{sw:.1f}" stroke-linecap="round"/>')
    parts.append(f'<path d="{ra}" fill="none" stroke="{stroke}" stroke-width="{sw:.1f}" stroke-linecap="round"/>')

    hx, hy = top_x, head_cy
    parts.append(
        f'<circle cx="{_j(rng, hx, 1.5)}" cy="{_j(rng, hy, 1.5)}" r="{head_r:.1f}" '
        f'fill="{head_fill}" stroke="{stroke}" stroke-width="{sw:.1f}"/>'
    )

    ex_off = 22 * s
    ey = hy - 8 * s
    lx, rx = hx - ex_off + 6 * s * f, hx + ex_off + 6 * s * f
    my = hy + 28 * s

    if pose in ("shocked", "awake_in_bed"):
        parts.append(f'<circle cx="{lx:.1f}" cy="{ey:.1f}" r="{12*s:.1f}" fill="{WHITE}" stroke="{INK}" stroke-width="{5*s:.1f}"/>')
        parts.append(f'<circle cx="{rx:.1f}" cy="{ey:.1f}" r="{12*s:.1f}" fill="{WHITE}" stroke="{INK}" stroke-width="{5*s:.1f}"/>')
        parts.append(f'<circle cx="{lx:.1f}" cy="{ey:.1f}" r="{4.5*s:.1f}" fill="{INK}"/>')
        parts.append(f'<circle cx="{rx:.1f}" cy="{ey:.1f}" r="{4.5*s:.1f}" fill="{INK}"/>')
        if pose == "shocked":
            parts.append(f'<ellipse cx="{hx + 5*s*f:.1f}" cy="{my:.1f}" rx="{13*s:.1f}" ry="{18*s:.1f}" fill="{INK}"/>')
        else:
            parts.append(f'<path d="M {lx - 12*s:.1f},{ey + 18*s:.1f} Q {lx:.1f},{ey + 24*s:.1f} {lx + 12*s:.1f},{ey + 18*s:.1f}" fill="none" stroke="#6B7280" stroke-width="{3.5*s:.1f}" stroke-linecap="round"/>')
            parts.append(f'<path d="M {rx - 12*s:.1f},{ey + 18*s:.1f} Q {rx:.1f},{ey + 24*s:.1f} {rx + 12*s:.1f},{ey + 18*s:.1f}" fill="none" stroke="#6B7280" stroke-width="{3.5*s:.1f}" stroke-linecap="round"/>')
            parts.append(f'<line x1="{hx - 14*s:.1f}" y1="{my:.1f}" x2="{hx + 20*s:.1f}" y2="{my:.1f}" stroke="{INK}" stroke-width="{5.5*s:.1f}" stroke-linecap="round"/>')
    elif pose == "cringe":
        parts.append(f'<ellipse cx="{lx - 10*s:.1f}" cy="{ey + 18*s:.1f}" rx="{15*s:.1f}" ry="{8*s:.1f}" fill="{ACCENT_RED}" opacity="0.35"/>')
        parts.append(f'<ellipse cx="{rx + 10*s:.1f}" cy="{ey + 18*s:.1f}" rx="{15*s:.1f}" ry="{8*s:.1f}" fill="{ACCENT_RED}" opacity="0.35"/>')
        parts.append(f'<polyline points="{lx-10*s:.1f},{ey-10*s:.1f} {lx+8*s:.1f},{ey:.1f} {lx-10*s:.1f},{ey+10*s:.1f}" fill="none" stroke="{INK}" stroke-width="{6*s:.1f}" stroke-linecap="round" stroke-linejoin="round"/>')
        parts.append(f'<polyline points="{rx+10*s:.1f},{ey-10*s:.1f} {rx-8*s:.1f},{ey:.1f} {rx+10*s:.1f},{ey+10*s:.1f}" fill="none" stroke="{INK}" stroke-width="{6*s:.1f}" stroke-linecap="round" stroke-linejoin="round"/>')
        parts.append(f'<path d="M {hx - 20*s:.1f},{my:.1f} Q {hx - 10*s:.1f},{my - 9*s:.1f} {hx:.1f},{my:.1f} T {hx + 20*s:.1f},{my:.1f}" fill="none" stroke="{INK}" stroke-width="{5.5*s:.1f}" stroke-linecap="round"/>')
    elif pose == "celebrating":
        parts.append(f'<path d="M {lx - 11*s:.1f},{ey + 4*s:.1f} Q {lx:.1f},{ey - 12*s:.1f} {lx + 11*s:.1f},{ey + 4*s:.1f}" fill="none" stroke="{INK}" stroke-width="{6*s:.1f}" stroke-linecap="round"/>')
        parts.append(f'<path d="M {rx - 11*s:.1f},{ey + 4*s:.1f} Q {rx:.1f},{ey - 12*s:.1f} {rx + 11*s:.1f},{ey + 4*s:.1f}" fill="none" stroke="{INK}" stroke-width="{6*s:.1f}" stroke-linecap="round"/>')
        parts.append(f'<path d="M {hx - 24*s:.1f},{my - 6*s:.1f} Q {hx:.1f},{my + 22*s:.1f} {hx + 24*s:.1f},{my - 6*s:.1f}" fill="none" stroke="{INK}" stroke-width="{6*s:.1f}" stroke-linecap="round"/>')
    elif pose == "stressed":
        parts.append(f'<line x1="{lx - 12*s:.1f}" y1="{ey - 22*s:.1f}" x2="{lx + 12*s:.1f}" y2="{ey - 12*s:.1f}" stroke="{INK}" stroke-width="{5*s:.1f}" stroke-linecap="round"/>')
        parts.append(f'<line x1="{rx + 12*s:.1f}" y1="{ey - 22*s:.1f}" x2="{rx - 12*s:.1f}" y2="{ey - 12*s:.1f}" stroke="{INK}" stroke-width="{5*s:.1f}" stroke-linecap="round"/>')
        parts.append(f'<circle cx="{lx:.1f}" cy="{ey:.1f}" r="{6.5*s:.1f}" fill="{INK}"/>')
        parts.append(f'<circle cx="{rx:.1f}" cy="{ey:.1f}" r="{6.5*s:.1f}" fill="{INK}"/>')
        parts.append(f'<path d="M {hx - 22*s:.1f},{my + 6*s:.1f} Q {hx:.1f},{my - 12*s:.1f} {hx + 22*s:.1f},{my + 6*s:.1f}" fill="none" stroke="{INK}" stroke-width="{5.5*s:.1f}" stroke-linecap="round"/>')
    else:
        parts.append(f'<circle cx="{lx:.1f}" cy="{ey:.1f}" r="{7.5*s:.1f}" fill="{INK}"/>')
        parts.append(f'<circle cx="{rx:.1f}" cy="{ey:.1f}" r="{7.5*s:.1f}" fill="{INK}"/>')
        if pose in ("thinking", "curious"):
            parts.append(f'<path d="M {rx - 10*s:.1f},{ey - 24*s:.1f} Q {rx:.1f},{ey - 32*s:.1f} {rx + 12*s:.1f},{ey - 22*s:.1f}" fill="none" stroke="{INK}" stroke-width="{4.5*s:.1f}" stroke-linecap="round"/>')
            parts.append(f'<path d="M {hx - 12*s:.1f},{my + 2*s:.1f} Q {hx + 4*s:.1f},{my - 4*s:.1f} {hx + 16*s:.1f},{my + 2*s:.1f}" fill="none" stroke="{INK}" stroke-width="{5.5*s:.1f}" stroke-linecap="round"/>')
        else:
            parts.append(f'<path d="M {hx - 18*s:.1f},{my - 2*s:.1f} Q {hx + 4*s*f:.1f},{my + 14*s:.1f} {hx + 20*s:.1f},{my - 2*s:.1f}" fill="none" stroke="{INK}" stroke-width="{5.5*s:.1f}" stroke-linecap="round"/>')

    if pose in ("shocked", "awake_in_bed"):
        for ang in (-55, -25, 25, 55):
            rad = math.radians(ang - 90)
            x1 = hx + math.cos(rad) * (head_r + 22 * s)
            y1 = hy + math.sin(rad) * (head_r + 22 * s)
            x2 = hx + math.cos(rad) * (head_r + 52 * s)
            y2 = hy + math.sin(rad) * (head_r + 52 * s)
            parts.append(
                f'<line x1="{_j(rng, x1)}" y1="{_j(rng, y1)}" x2="{_j(rng, x2)}" y2="{_j(rng, y2)}" '
                f'stroke="{ACCENT_RED}" stroke-width="{7*s:.1f}" stroke-linecap="round"/>'
            )
    elif pose == "cringe":
        sx, sy = hx + (head_r + 18 * s) * f, hy - 35 * s
        parts.append(
            f'<path d="M {sx:.1f},{sy - 20*s:.1f} Q {sx + 16*s:.1f},{sy + 8*s:.1f} {sx:.1f},{sy + 18*s:.1f} '
            f'Q {sx - 16*s:.1f},{sy + 8*s:.1f} {sx:.1f},{sy - 20*s:.1f} Z" fill="{ACCENT_SKY}" stroke="{INK}" stroke-width="{4.5*s:.1f}"/>'
        )
    elif pose == "stressed":
        qx, qy = hx, hy - head_r - 48 * s
        parts.append(
            f'<path d="M {qx-35*s:.1f},{qy:.1f} C {qx-50*s:.1f},{qy-30*s:.1f} {qx-10*s:.1f},{qy-40*s:.1f} {qx:.1f},{qy-18*s:.1f} '
            f'C {qx+15*s:.1f},{qy-45*s:.1f} {qx+55*s:.1f},{qy-25*s:.1f} {qx+35*s:.1f},{qy+5*s:.1f} '
            f'C {qx+50*s:.1f},{qy+22*s:.1f} {qx-20*s:.1f},{qy+25*s:.1f} {qx-35*s:.1f},{qy:.1f}" '
            f'fill="none" stroke="{ACCENT_RED}" stroke-width="{6*s:.1f}" stroke-linecap="round"/>'
        )
    elif pose in ("thinking", "curious"):
        qx, qy = hx + (head_r + 48 * s) * f, hy - 48 * s
        parts.append(
            f'<text x="{_j(rng, qx)}" y="{_j(rng, qy)}" font-family="DejaVu Sans, sans-serif" font-weight="900" '
            f'font-size="{76*s:.0f}" fill="{ACCENT_RED}" stroke="{INK}" stroke-width="{3*s:.1f}">?</text>'
        )

    return "\n".join(parts)


def _draw_prop(prop: str, cx: float, cy: float, rng: random.Random) -> str:
    if prop == "clock":
        return f"""
        <circle cx="{cx}" cy="{cy}" r="125" fill="{WHITE}" stroke="{INK}" stroke-width="11"/>
        <circle cx="{cx}" cy="{cy}" r="106" fill="#FEF3C7" stroke="none"/>
        <line x1="{cx}" y1="{cy}" x2="{cx}" y2="{cy - 68}" stroke="{INK}" stroke-width="10" stroke-linecap="round"/>
        <line x1="{cx}" y1="{cy}" x2="{cx + 55}" y2="{cy + 28}" stroke="{ACCENT_RED}" stroke-width="9" stroke-linecap="round"/>
        <circle cx="{cx}" cy="{cy}" r="12" fill="{INK}"/>
        <path d="M {cx-95},{cy-110} Q {cx-65},{cy-155} {cx-30},{cy-120}" fill="{ACCENT_RED}" stroke="{INK}" stroke-width="9"/>
        <path d="M {cx+95},{cy-110} Q {cx+65},{cy-155} {cx+30},{cy-120}" fill="{ACCENT_RED}" stroke="{INK}" stroke-width="9"/>
        """
    if prop == "phone":
        return f"""
        <rect x="{cx-95}" y="{cy-165}" width="190" height="330" rx="28" fill="#334155" stroke="{INK}" stroke-width="11"/>
        <rect x="{cx-76}" y="{cy-130}" width="152" height="245" rx="12" fill="#E0F2FE" stroke="{INK}" stroke-width="6"/>
        <circle cx="{cx}" cy="{cy+138}" r="12" fill="{WHITE}"/>
        <rect x="{cx-55}" y="{cy-95}" width="110" height="36" rx="10" fill="{ACCENT_RED}" stroke="{INK}" stroke-width="5"/>
        <rect x="{cx-55}" y="{cy-40}" width="92" height="24" rx="8" fill="{WHITE}" stroke="{INK}" stroke-width="4"/>
        <rect x="{cx-55}" y="{cy}" width="108" height="24" rx="8" fill="{WHITE}" stroke="{INK}" stroke-width="4"/>
        """
    if prop == "megaphone":
        return f"""
        <polygon points="{cx-110},{cy-20} {cx+80},{cy-110} {cx+80},{cy+95} {cx-110},{cy+30}" fill="{ACCENT_RED}" stroke="{INK}" stroke-width="10" stroke-linejoin="round"/>
        <rect x="{cx-100}" y="{cy+25}" width="36" height="82" rx="10" fill="{WHITE}" stroke="{INK}" stroke-width="9"/>
        <path d="M {cx+115},{cy-55} Q {cx+150},{cy} {cx+115},{cy+55}" fill="none" stroke="{ACCENT_GOLD}" stroke-width="10" stroke-linecap="round"/>
        <path d="M {cx+150},{cy-85} Q {cx+195},{cy} {cx+150},{cy+85}" fill="none" stroke="{ACCENT_RED}" stroke-width="10" stroke-linecap="round"/>
        """
    if prop == "magnifier":
        return f"""
        <line x1="{cx+70}" y1="{cy+70}" x2="{cx+165}" y2="{cy+165}" stroke="#92400E" stroke-width="26" stroke-linecap="round"/>
        <line x1="{cx+70}" y1="{cy+70}" x2="{cx+165}" y2="{cy+165}" stroke="{INK}" stroke-width="10" stroke-linecap="round"/>
        <circle cx="{cx}" cy="{cy}" r="110" fill="#E0F2FE" stroke="{INK}" stroke-width="12"/>
        <path d="M {cx-65},{cy-45} Q {cx-35},{cy-75} {cx+10},{cy-68}" fill="none" stroke="{WHITE}" stroke-width="12" stroke-linecap="round"/>
        """
    if prop == "shield":
        return f"""
        <path d="M {cx},{cy-150} L {cx+125},{cy-95} L {cx+110},{cy+45} Q {cx},{cy+160} {cx},{cy+160} Q {cx-110},{cy+45} {cx-110},{cy+45} L {cx-125},{cy-95} Z"
              fill="{ACCENT_SKY}" stroke="{INK}" stroke-width="11" stroke-linejoin="round"/>
        <polyline points="{cx-48},{cy+5} {cx-10},{cy+45} {cx+58},{cy-35}" fill="none" stroke="{WHITE}" stroke-width="18" stroke-linecap="round" stroke-linejoin="round"/>
        """
    if prop == "book":
        return f"""
        <path d="M {cx-150},{cy-95} Q {cx-75},{cy-120} {cx},{cy-90} Q {cx+75},{cy-120} {cx+150},{cy-95} L {cx+150},{cy+115} Q {cx+75},{cy+90} {cx},{cy+115} Q {cx-75},{cy+90} {cx-150},{cy+115} Z"
              fill="{WHITE}" stroke="{INK}" stroke-width="10" stroke-linejoin="round"/>
        <line x1="{cx}" y1="{cy-90}" x2="{cx}" y2="{cy+115}" stroke="{INK}" stroke-width="9"/>
        <line x1="{cx-115}" y1="{cy-40}" x2="{cx-30}" y2="{cy-40}" stroke="#94A3B8" stroke-width="8" stroke-linecap="round"/>
        <line x1="{cx-115}" y1="{cy}" x2="{cx-30}" y2="{cy}" stroke="#94A3B8" stroke-width="8" stroke-linecap="round"/>
        <line x1="{cx+30}" y1="{cy-40}" x2="{cx+115}" y2="{cy-40}" stroke="#94A3B8" stroke-width="8" stroke-linecap="round"/>
        <line x1="{cx+30}" y1="{cy}" x2="{cx+115}" y2="{cy}" stroke="#94A3B8" stroke-width="8" stroke-linecap="round"/>
        """
    if prop == "arrow":
        return f"""
        <path d="M {cx-140},{cy+70} Q {cx-20},{cy+50} {cx+85},{cy-65}" fill="none" stroke="{ACCENT_RED}" stroke-width="22" stroke-linecap="round"/>
        <polygon points="{cx+125},{cy-105} {cx+40},{cy-82} {cx+98},{cy-22}" fill="{ACCENT_RED}" stroke="{INK}" stroke-width="8" stroke-linejoin="round"/>
        """
    rays = []
    for ang in range(0, 360, 45):
        rad = math.radians(ang)
        x1, y1 = cx + math.cos(rad) * 105, cy - 25 + math.sin(rad) * 105
        x2, y2 = cx + math.cos(rad) * 145, cy - 25 + math.sin(rad) * 145
        rays.append(f'<line x1="{_j(rng, x1)}" y1="{_j(rng, y1)}" x2="{_j(rng, x2)}" y2="{_j(rng, y2)}" stroke="{ACCENT_GOLD}" stroke-width="10" stroke-linecap="round"/>')
    return (
        "\n".join(rays)
        + f"""
        <circle cx="{cx}" cy="{cy-25}" r="82" fill="{ACCENT_GOLD}" stroke="{INK}" stroke-width="10"/>
        <rect x="{cx-38}" y="{cy+48}" width="76" height="46" rx="10" fill="#CBD5E1" stroke="{INK}" stroke-width="9"/>
        <line x1="{cx-32}" y1="{cy+66}" x2="{cx+32}" y2="{cy+66}" stroke="{INK}" stroke-width="6"/>
        <line x1="{cx-26}" y1="{cy+82}" x2="{cx+26}" y2="{cy+82}" stroke="{INK}" stroke-width="6"/>
        """
    )


def _draw_overlay_pill(text: str) -> str:
    clean = str(text or "").strip()
    if not clean:
        return ""
    if len(clean) > 34:
        clean = clean[:31].rstrip() + "..."
    esc = html.escape(clean)
    box_w = max(210, min(680, len(clean) * 26 + 76))
    return f"""
    <g id="overlay-pill">
      <rect x="74" y="64" width="{box_w}" height="82" rx="41" fill="{WHITE}" stroke="{INK}" stroke-width="8"/>
      <circle cx="116" cy="105" r="14" fill="{ACCENT_RED}"/>
      <text x="148" y="121" font-family="DejaVu Sans, sans-serif" font-weight="900" font-size="40" fill="{INK}">{esc}</text>
    </g>
    """


def build_ink_explainer_svg(scene: dict[str, Any], scene_idx: int, boil_frame: int) -> tuple[str, str]:
    plan = classify_scene(scene, scene_idx)
    env = plan["env"]
    pose = plan["pose"]
    prop = plan["prop"]
    clock_label = plan["clock_label"]
    overlay = plan["overlay_text"]

    seed_src = f"{scene_idx}:{env}:{pose}:{boil_frame}"
    seed = int(hashlib.md5(seed_src.encode()).hexdigest()[:8], 16)
    rng = random.Random(seed)
    layers: list[str] = []

    if env == "bedroom_night":
        clock_txt = html.escape(clock_label or "2:14 AM")
        layers.append(f"""
        <rect width="1920" height="1080" fill="{ACCENT_NAVY}"/>
        <rect x="0" y="830" width="1920" height="250" fill="#121827"/>
        <line x1="0" y1="830" x2="1920" y2="830" stroke="{INK}" stroke-width="10"/>
        <rect x="1320" y="130" width="420" height="360" rx="18" fill="#0F172A" stroke="{INK}" stroke-width="12"/>
        <circle cx="1615" cy="240" r="56" fill="#FEF08A"/>
        <circle cx="1642" cy="224" r="48" fill="#0F172A"/>
        <circle cx="1410" cy="210" r="6" fill="{WHITE}"/>
        <circle cx="1485" cy="185" r="5" fill="{WHITE}"/>
        <circle cx="1390" cy="310" r="4" fill="{WHITE}"/>
        <circle cx="1540" cy="340" r="5" fill="{WHITE}"/>
        <line x1="1530" y1="130" x2="1530" y2="490" stroke="{INK}" stroke-width="10"/>
        <line x1="1320" y1="310" x2="1740" y2="310" stroke="{INK}" stroke-width="10"/>
        <rect x="460" y="420" width="660" height="420" rx="24" fill="#6D4C41" stroke="{INK}" stroke-width="12"/>
        <rect x="520" y="490" width="540" height="230" rx="34" fill="#E2E8F0" stroke="{INK}" stroke-width="10"/>
        """)
        layers.append(_draw_stickman(790, 910, scale=1.08, pose="awake_in_bed", facing=1, rng=rng, dark_bg=True))
        layers.append(f"""
        <rect x="430" y="695" width="720" height="210" rx="38" fill="#60A5FA" stroke="{INK}" stroke-width="12"/>
        <path d="M 430,750 Q 790,715 1150,750" fill="none" stroke="{WHITE}" stroke-width="12" stroke-linecap="round"/>
        <rect x="1220" y="635" width="320" height="225" rx="16" fill="#8D6E63" stroke="{INK}" stroke-width="11"/>
        <line x1="1220" y1="745" x2="1540" y2="745" stroke="{INK}" stroke-width="9"/>
        <circle cx="1380" cy="690" r="10" fill="#FDE68A" stroke="{INK}" stroke-width="5"/>
        <polygon points="1410,490 1510,490 1535,575 1385,575" fill="#FDE047" stroke="{INK}" stroke-width="9" stroke-linejoin="round"/>
        <rect x="1448" y="575" width="24" height="60" fill="#CBD5E1" stroke="{INK}" stroke-width="8"/>
        <rect x="1245" y="555" width="165" height="82" rx="14" fill="#0F172A" stroke="{INK}" stroke-width="8"/>
        <text x="1327" y="611" text-anchor="middle" font-family="DejaVu Sans, monospace" font-weight="900" font-size="34" fill="{ACCENT_RED}">{clock_txt}</text>
        """)
        if overlay and overlay.upper() != clock_txt.upper():
            layers.append(_draw_overlay_pill(overlay))

    elif env == "memory_replay":
        layers.append(f"""
        <rect width="1920" height="1080" fill="{CREAM}"/>
        <rect x="0" y="860" width="1920" height="220" fill="#F1E9DA"/>
        <line x1="0" y1="860" x2="1920" y2="860" stroke="{INK}" stroke-width="9"/>
        """)
        layers.append(_draw_stickman(470, 860, scale=1.12, pose="cringe", facing=1, rng=rng))
        layers.append(f"""
        <circle cx="670" cy="450" r="22" fill="{WHITE}" stroke="{INK}" stroke-width="8"/>
        <circle cx="745" cy="390" r="34" fill="{WHITE}" stroke="{INK}" stroke-width="8"/>
        <rect x="830" y="140" width="940" height="610" rx="64" fill="#FEF2F2" stroke="{INK}" stroke-width="11" stroke-dasharray="26 14"/>
        <rect x="880" y="185" width="240" height="58" rx="29" fill="{ACCENT_RED}" stroke="{INK}" stroke-width="6"/>
        <text x="1000" y="226" text-anchor="middle" font-family="DejaVu Sans, sans-serif" font-weight="900" font-size="30" fill="{WHITE}">REPLAY HD</text>
        <line x1="900" y1="680" x2="1700" y2="680" stroke="{INK}" stroke-width="7" stroke-linecap="round"/>
        """)
        layers.append(_draw_stickman(1180, 680, scale=0.72, pose="waving", facing=1, rng=rng))
        layers.append(_draw_stickman(1480, 680, scale=0.68, pose="curious", facing=-1, rng=rng))
        if overlay:
            layers.append(_draw_overlay_pill(overlay))

    elif env == "brain_lab":
        layers.append(f"""
        <rect width="1920" height="1080" fill="#F3F7FB"/>
        <rect x="0" y="860" width="1920" height="220" fill="#E2ECF5"/>
        <line x1="0" y1="860" x2="1920" y2="860" stroke="{INK}" stroke-width="9"/>
        """)
        layers.append(_draw_stickman(520, 860, scale=1.12, pose=pose if pose != "awake_in_bed" else "pointing", facing=1, rng=rng))
        bx, by = 1320, 460
        layers.append(f"""
        <g id="cartoon-brain">
          <ellipse cx="{bx}" cy="{by+220}" rx="220" ry="28" fill="rgba(20,20,20,0.10)"/>
          <path d="M {bx-170},{by+60} C {bx-250},{by+50} {bx-260},{by-90} {bx-160},{by-130}
                   C {bx-140},{by-230} {bx-10},{by-240} {bx+20},{by-175}
                   C {bx+90},{by-245} {bx+225},{by-205} {bx+215},{by-95}
                   C {bx+285},{by-45} {bx+260},{by+95} {bx+155},{by+95}
                   C {bx+120},{by+145} {bx-20},{by+145} {bx-60},{by+105}
                   C {bx-120},{by+135} {bx-185},{by+110} {bx-170},{by+60} Z"
                fill="{ACCENT_PINK}" stroke="{INK}" stroke-width="12" stroke-linejoin="round"/>
          <path d="M {bx-135},{by-35} Q {bx-65},{by-95} {bx-15},{by-30} T {bx+95},{by-55}" fill="none" stroke="{INK}" stroke-width="9" stroke-linecap="round"/>
          <path d="M {bx-110},{by+35} Q {bx-25},{by-10} {bx+45},{by+40} T {bx+165},{by+15}" fill="none" stroke="{INK}" stroke-width="9" stroke-linecap="round"/>
          <path d="M {bx+5},{by-165} Q {bx+25},{by-90} {bx-5},{by-10}" fill="none" stroke="{INK}" stroke-width="8" stroke-linecap="round"/>
          <polygon points="{_j(rng, bx-210)},{_j(rng, by-180)} {_j(rng, bx-165)},{_j(rng, by-175)} {_j(rng, bx-185)},{_j(rng, by-125)} {_j(rng, bx-135)},{_j(rng, by-130)} {_j(rng, bx-195)},{_j(rng, by-75)}"
                   fill="{ACCENT_GOLD}" stroke="{INK}" stroke-width="6" stroke-linejoin="round"/>
          <polygon points="{_j(rng, bx+210)},{_j(rng, by-195)} {_j(rng, bx+255)},{_j(rng, by-190)} {_j(rng, bx+225)},{_j(rng, by-135)} {_j(rng, bx+275)},{_j(rng, by-140)} {_j(rng, bx+205)},{_j(rng, by-85)}"
                   fill="{ACCENT_RED}" stroke="{INK}" stroke-width="6" stroke-linejoin="round"/>
        </g>
        """)
        if overlay:
            layers.append(_draw_overlay_pill(overlay))

    elif env == "ancient_world":
        layers.append(f"""
        <rect width="1920" height="1080" fill="#FEF3C7"/>
        <circle cx="1560" cy="210" r="105" fill="#FDE047" stroke="{INK}" stroke-width="9"/>
        <path d="M 0,720 Q 420,560 920,690 T 1920,650 L 1920,1080 L 0,1080 Z" fill="#D9B99B" stroke="{INK}" stroke-width="9"/>
        <path d="M 0,835 Q 640,785 1280,840 T 1920,820 L 1920,1080 L 0,1080 Z" fill="#C49A6C" stroke="{INK}" stroke-width="10"/>
        <ellipse cx="1360" cy="870" rx="145" ry="26" fill="rgba(20,20,20,0.16)"/>
        <line x1="1270" y1="875" x2="1450" y2="835" stroke="#5D4037" stroke-width="26" stroke-linecap="round"/>
        <line x1="1270" y1="835" x2="1450" y2="875" stroke="#4E342E" stroke-width="26" stroke-linecap="round"/>
        <path d="M 1360,{_j(rng, 650, 8)} Q 1445,745 1410,845 Q 1360,865 1310,845 Q 1275,745 1360,{_j(rng, 650, 8)} Z"
              fill="{ACCENT_RED}" stroke="{INK}" stroke-width="10" stroke-linejoin="round"/>
        <path d="M 1360,{_j(rng, 715, 6)} Q 1405,775 1385,840 Q 1360,852 1335,840 Q 1315,775 1360,{_j(rng, 715, 6)} Z"
              fill="{ACCENT_GOLD}" stroke="{INK}" stroke-width="6"/>
        """)
        layers.append(_draw_stickman(680, 855, scale=1.10, pose=pose if pose != "awake_in_bed" else "curious", facing=1, rng=rng))
        if overlay:
            layers.append(_draw_overlay_pill(overlay))

    elif env == "split_compare":
        layers.append(f"""
        <rect x="0" y="0" width="960" height="1080" fill="#FEF2F2"/>
        <rect x="960" y="0" width="960" height="1080" fill="#ECFDF5"/>
        <line x1="0" y1="860" x2="1920" y2="860" stroke="{INK}" stroke-width="9"/>
        <line x1="960" y1="0" x2="960" y2="1080" stroke="{INK}" stroke-width="12"/>
        <circle cx="480" cy="215" r="76" fill="{ACCENT_RED}" stroke="{INK}" stroke-width="10"/>
        <line x1="444" y1="179" x2="516" y2="251" stroke="{WHITE}" stroke-width="18" stroke-linecap="round"/>
        <line x1="516" y1="179" x2="444" y2="251" stroke="{WHITE}" stroke-width="18" stroke-linecap="round"/>
        <circle cx="1440" cy="215" r="76" fill="{ACCENT_MINT}" stroke="{INK}" stroke-width="10"/>
        <polyline points="1400,218 1430,248 1484,186" fill="none" stroke="{WHITE}" stroke-width="18" stroke-linecap="round" stroke-linejoin="round"/>
        """)
        layers.append(_draw_stickman(480, 860, scale=1.02, pose="stressed", facing=1, rng=rng))
        layers.append(_draw_stickman(1440, 860, scale=1.02, pose="celebrating", facing=-1, rng=rng))
        if overlay:
            layers.append(_draw_overlay_pill(overlay))

    elif env == "social_spotlight":
        layers.append(f"""
        <rect width="1920" height="1080" fill="#E2E8F0"/>
        <polygon points="960,0 590,940 1330,940" fill="#FEF9C3" opacity="0.72"/>
        <rect x="0" y="860" width="1920" height="220" fill="#CBD5E1"/>
        <line x1="0" y1="860" x2="1920" y2="860" stroke="{INK}" stroke-width="9"/>
        """)
        layers.append(_draw_stickman(340, 835, scale=0.82, pose="curious", facing=1, rng=rng))
        layers.append(_draw_stickman(1580, 835, scale=0.82, pose="curious", facing=-1, rng=rng))
        layers.append(_draw_stickman(960, 875, scale=1.15, pose=pose if pose != "awake_in_bed" else "cringe", facing=1, rng=rng))
        if overlay:
            layers.append(_draw_overlay_pill(overlay))

    elif env == "desk_work":
        layers.append(f"""
        <rect width="1920" height="1080" fill="{CREAM}"/>
        <rect x="0" y="860" width="1920" height="220" fill="#EFE7D6"/>
        <line x1="0" y1="860" x2="1920" y2="860" stroke="{INK}" stroke-width="9"/>
        """)
        layers.append(_draw_stickman(660, 860, scale=1.08, pose=pose if pose != "awake_in_bed" else "stressed", facing=1, rng=rng))
        layers.append(f"""
        <rect x="930" y="610" width="760" height="36" rx="10" fill="#B08968" stroke="{INK}" stroke-width="10"/>
        <rect x="980" y="646" width="32" height="214" fill="#8D6E63" stroke="{INK}" stroke-width="9"/>
        <rect x="1608" y="646" width="32" height="214" fill="#8D6E63" stroke="{INK}" stroke-width="9"/>
        <polygon points="1120,440 1370,440 1410,605 1160,605" fill="#94A3B8" stroke="{INK}" stroke-width="10" stroke-linejoin="round"/>
        <polygon points="1145,462 1352,462 1384,585 1178,585" fill="#BAE6FD" stroke="{INK}" stroke-width="5"/>
        <line x1="1080" y1="608" x2="1440" y2="608" stroke="{INK}" stroke-width="12" stroke-linecap="round"/>
        <rect x="1500" y="530" width="68" height="78" rx="10" fill="{WHITE}" stroke="{INK}" stroke-width="8"/>
        <path d="M 1568,548 Q 1598,548 1598,572 Q 1598,594 1568,594" fill="none" stroke="{INK}" stroke-width="8"/>
        <path d="M 1522,{_j(rng, 510)} Q 1512,485 1528,465" fill="none" stroke="#94A3B8" stroke-width="6" stroke-linecap="round"/>
        <path d="M 1548,{_j(rng, 510)} Q 1558,485 1542,465" fill="none" stroke="#94A3B8" stroke-width="6" stroke-linecap="round"/>
        """)
        if overlay:
            layers.append(_draw_overlay_pill(overlay))

    elif env == "money_economy":
        layers.append(f"""
        <rect width="1920" height="1080" fill="{CREAM}"/>
        <rect x="0" y="860" width="1920" height="220" fill="#F1E9DA"/>
        <line x1="0" y1="860" x2="1920" y2="860" stroke="{INK}" stroke-width="9"/>
        <rect x="960" y="180" width="780" height="540" rx="22" fill="{WHITE}" stroke="{INK}" stroke-width="11"/>
        <rect x="1060" y="540" width="105" height="120" rx="8" fill="{ACCENT_SKY}" stroke="{INK}" stroke-width="8"/>
        <rect x="1220" y="450" width="105" height="210" rx="8" fill="{ACCENT_GOLD}" stroke="{INK}" stroke-width="8"/>
        <rect x="1380" y="340" width="105" height="320" rx="8" fill="{ACCENT_MINT}" stroke="{INK}" stroke-width="8"/>
        <rect x="1540" y="255" width="105" height="405" rx="8" fill="{ACCENT_RED}" stroke="{INK}" stroke-width="8"/>
        <line x1="1020" y1="660" x2="1685" y2="660" stroke="{INK}" stroke-width="9" stroke-linecap="round"/>
        """)
        layers.append(_draw_stickman(520, 860, scale=1.12, pose="pointing", facing=1, rng=rng))
        if overlay:
            layers.append(_draw_overlay_pill(overlay))

    elif env == "body_health":
        layers.append(f"""
        <rect width="1920" height="1080" fill="#F8FAFC"/>
        <rect x="0" y="860" width="1920" height="220" fill="#E2E8F0"/>
        <line x1="0" y1="860" x2="1920" y2="860" stroke="{INK}" stroke-width="9"/>
        <path d="M 1350,610 C 1170,485 1135,310 1245,255 C 1310,222 1350,280 1350,315 C 1350,280 1390,222 1455,255 C 1565,310 1530,485 1350,610 Z"
              fill="{ACCENT_RED}" stroke="{INK}" stroke-width="12" stroke-linejoin="round"/>
        <polyline points="1030,680 1190,680 1245,590 1300,745 1365,610 1415,680 1680,680"
                  fill="none" stroke="{INK}" stroke-width="11" stroke-linecap="round" stroke-linejoin="round"/>
        """)
        layers.append(_draw_stickman(530, 860, scale=1.12, pose=pose if pose != "awake_in_bed" else "pointing", facing=1, rng=rng))
        if overlay:
            layers.append(_draw_overlay_pill(overlay))

    else:
        layers.append(f"""
        <rect width="1920" height="1080" fill="{CREAM}"/>
        <rect x="0" y="860" width="1920" height="220" fill="#F1E9DA"/>
        <line x1="0" y1="860" x2="1920" y2="860" stroke="{INK}" stroke-width="9"/>
        """)
        layers.append(_draw_stickman(560, 860, scale=1.14, pose=pose if pose != "awake_in_bed" else "pointing", facing=1, rng=rng))
        layers.append(_draw_prop(prop, 1340, 480, rng))
        if overlay:
            layers.append(_draw_overlay_pill(overlay))

    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {CANVAS_W} {CANVAS_H}" '
        f'width="{CANVAS_W}" height="{CANVAS_H}">\n'
        + "\n".join(layers)
        + "\n</svg>\n"
    )
    return svg, plan["sfx"]


def render_svg_to_png(svg_str: str, out_png: Path) -> None:
    import cairosvg  # type: ignore
    cairosvg.svg2png(
        bytestring=svg_str.encode("utf-8"),
        write_to=str(out_png),
        output_width=CANVAS_W,
        output_height=CANVAS_H,
    )


def render_scene_segment(
    scene: dict[str, Any],
    scene_idx: int,
    work_dir: Path,
    out_mp4: Path,
    *,
    dry_run: bool = False,
) -> str:
    sid = int(scene.get("scene_id") or scene.get("beat_id") or scene_idx)
    dur = max(1.2, float(scene.get("duration_sec") or 3.0))
    sc_dir = work_dir / f"scene_{sid:03d}"
    sc_dir.mkdir(parents=True, exist_ok=True)

    sfx_name = "pop.wav"
    boil_pngs: list[Path] = []
    for b in range(3):
        svg_str, sfx_name = build_ink_explainer_svg(scene, scene_idx, b)
        (sc_dir / f"boil_{b}.svg").write_text(svg_str, encoding="utf-8")
        png_path = sc_dir / f"boil_{b}.png"
        if not dry_run:
            render_svg_to_png(svg_str, png_path)
        boil_pngs.append(png_path)

    if dry_run:
        return sfx_name

    boil_list = sc_dir / "boil_concat.txt"
    step = 1.0 / 6.0
    n_steps = max(3, int(math.ceil(dur / step)) + 2)
    lines = []
    for i in range(n_steps):
        p = boil_pngs[i % 3]
        lines.append(f"file '{p.resolve().as_posix()}'")
        lines.append(f"duration {step:.4f}")
    lines.append(f"file '{boil_pngs[0].resolve().as_posix()}'")
    boil_list.write_text("\n".join(lines) + "\n", encoding="utf-8")

    total_frames = max(1, int(round(dur * DEFAULT_FPS)))
    z_expr = f"1.0+0.04*(on/{total_frames})" if (scene_idx % 2 == 1) else f"1.04-0.04*(on/{total_frames})"
    vf = (
        f"fps={DEFAULT_FPS},"
        f"scale=2048:1152:flags=lanczos,"
        f"zoompan=z='{z_expr}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d=1:s={CANVAS_W}x{CANVAS_H}:fps={DEFAULT_FPS},"
        f"format=yuv420p"
    )
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-f", "concat", "-safe", "0", "-i", str(boil_list),
            "-t", f"{dur:.3f}",
            "-vf", vf,
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
            "-pix_fmt", "yuv420p", "-an",
            str(out_mp4),
        ],
        check=True,
    )
    return sfx_name


def mix_audio_with_bed_and_sfx(
    narration_wav: Path,
    timings: list[dict[str, Any]],
    scene_sfx: list[str],
    input_dir: Path,
    out_wav: Path,
    *,
    dry_run: bool = False,
) -> Path:
    if dry_run:
        return narration_wav

    sfx_dir = None
    for cand in (
        input_dir / "assets" / "sfx",
        Path(__file__).resolve().parent.parent / "assets" / "sfx",
    ):
        if cand.exists():
            sfx_dir = cand
            break

    if not sfx_dir:
        shutil.copy2(narration_wav, out_wav)
        return out_wav

    inputs = ["-i", str(narration_wav)]
    filter_parts = ["[0:a]volume=1.0[narr]"]
    mix_labels = ["[narr]"]
    idx = 1

    bed = sfx_dir / "ambient_bed.wav"
    if bed.exists() and bed.stat().st_size > 1024:
        inputs += ["-stream_loop", "-1", "-i", str(bed)]
        filter_parts.append(f"[{idx}:a]volume=-26dB[bed]")
        mix_labels.append("[bed]")
        idx += 1

    for t_item, sfx_file in list(zip(timings, scene_sfx))[:24]:
        start_ms = int(round(float(t_item.get("start_sec") or 0.0) * 1000))
        if start_ms <= 50:
            continue
        sfx_path = sfx_dir / sfx_file
        if sfx_path.exists() and sfx_path.stat().st_size > 256:
            inputs += ["-i", str(sfx_path)]
            filter_parts.append(f"[{idx}:a]volume=-15dB,adelay={start_ms}|{start_ms}[sfx{idx}]")
            mix_labels.append(f"[sfx{idx}]")
            idx += 1

    if len(mix_labels) == 1:
        shutil.copy2(narration_wav, out_wav)
        return out_wav

    filter_parts.append(
        "".join(mix_labels) + f"amix=inputs={len(mix_labels)}:duration=first:dropout_transition=2:normalize=0[outa]"
    )
    try:
        subprocess.run(
            [
                "ffmpeg", "-y", *inputs,
                "-filter_complex", ";".join(filter_parts),
                "-map", "[outa]",
                "-c:a", "pcm_s16le", "-ar", str(SAMPLE_RATE), "-ac", "1",
                str(out_wav),
            ],
            check=True,
        )
        return out_wav
    except Exception as exc:
        print(f"[AUDIO] SFX mix skipped ({exc}); using clean mastered narration.", flush=True)
        shutil.copy2(narration_wav, out_wav)
        return out_wav


def assemble_final_1080p(
    seg_paths: list[Path],
    audio_wav: Path,
    out_mp4: Path,
    *,
    captions_ass: Path | None = None,
    dry_run: bool = False,
) -> Path:
    if dry_run:
        return out_mp4

    concat_txt = out_mp4.parent / "segments_concat.txt"
    concat_txt.write_text(
        "\n".join(f"file '{p.resolve().as_posix()}'" for p in seg_paths) + "\n",
        encoding="utf-8",
    )
    video_only = out_mp4.parent / "video_concat.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_txt), "-c", "copy", str(video_only)],
        check=True,
    )

    cmd = ["ffmpeg", "-y", "-i", str(video_only), "-i", str(audio_wav)]
    if captions_ass and captions_ass.exists():
        esc_ass = str(captions_ass.resolve()).replace("\\", "/").replace(":", "\\:")
        cmd += ["-vf", f"ass='{esc_ass}'"]
    cmd += [
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
        "-pix_fmt", "yuv420p",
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
                "User-Agent": "curiosity-kaggle-cpu-worker/2.0",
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
    parser = argparse.ArgumentParser(description="100% CPU Ink Explainer 2D Stickman Worker.")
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
        report_progress(f"Ink Explainer CPU Worker started for {job_slug} ({len(scenes)} scenes)")
        ensure_cpu_deps(dry_run=args.dry_run)

        timings_path = args.output_dir / "orpheus_line_timings.json"
        captions_ass_path = args.output_dir / "captions.ass"
        narration_wav = synthesize_audio_chatterbox_cpu(
            scenes,
            args.output_dir / "master_audio_chatterbox.wav",
            input_dir=args.input_dir,
            timings_out=timings_path,
            dry_run=args.dry_run,
        )

        timings = json.loads(timings_path.read_text(encoding="utf-8")) if timings_path.exists() else []
        write_ass_captions(timings, captions_ass_path)
        report_progress(f"Audio & captions synced ({len(scenes)} scenes); rendering Ink Explainer 2D scenes")

        scenes_work = args.output_dir / "svg_scenes"
        segs_dir = args.output_dir / "segments"
        segs_dir.mkdir(parents=True, exist_ok=True)
        seg_paths: list[Path] = []
        scene_sfx: list[str] = []

        for idx, sc in enumerate(scenes, start=1):
            sid = int(sc.get("scene_id") or sc.get("beat_id") or idx)
            out_seg = segs_dir / f"seg_{sid:03d}.mp4"
            sfx_name = render_scene_segment(sc, idx, scenes_work, out_seg, dry_run=args.dry_run)
            seg_paths.append(out_seg)
            scene_sfx.append(sfx_name)
            if idx == 1 or idx % 5 == 0 or idx == len(scenes):
                report_progress(f"Rendered {idx}/{len(scenes)} Ink Explainer 2D scenes")

        mixed_wav = mix_audio_with_bed_and_sfx(
            narration_wav,
            timings,
            scene_sfx,
            args.input_dir,
            args.output_dir / "master_audio_mixed.wav",
            dry_run=args.dry_run,
        )

        final_mp4 = assemble_final_1080p(
            seg_paths,
            mixed_wav,
            args.output_dir / "final_1080p.mp4",
            captions_ass=captions_ass_path if captions_ass_path.exists() else None,
            dry_run=args.dry_run,
        )
        report_progress(f"Finish: {final_mp4.name} ready ({len(scenes)} Ink Explainer scenes)")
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
