#!/usr/bin/env python3
"""True 30 fps cairocffi parametric stickman renderer with audio RMS speech sync & multi-core multiprocessing."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import cairocffi as cairo
import cairosvg
import numpy as np
import soundfile as sf

BASE_DIR = Path.home() / "youtube-channel"
DEFAULT_OUTPUT_DIR = BASE_DIR / "output"
FPS = 30

STAGE_COLORS = {
    "stage_white_grey": ("#FFFFFF", "#808080"),
    "stage_white_green": ("#FFFFFF", "#4CA62B"),
    "stage_white_tan": ("#FFFFFF", "#C69C6D"),
    "stage_sky": ("#6CA6DC", "#4CA62B"),
    "stage_space_navy": ("#1E3563", None),
}

CANONICAL_ACTIONS = (
    "talking_explain",
    "walking_in",
    "thinking_scratch",
    "slumped_exhausted",
    "frantic_typing",
    "pointing_chart",
    "shocked_recoil",
)

ACTION_ALIASES = {
    "talking_gesture": "talking_explain",
    "walking": "walking_in",
    "slumped_tired": "slumped_exhausted",
    "shocked_lean": "shocked_recoil",
}


def cosine_ease(u: float) -> float:
    u = max(0.0, min(1.0, u))
    return 0.5 * (1.0 - math.cos(math.pi * u))


def ease_out_cubic(u: float) -> float:
    u = max(0.0, min(1.0, u))
    return 1.0 - (1.0 - u) ** 3


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def escape_xml(s: str) -> str:
    return (
        s.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def normalize_action_tag(beat: dict[str, Any]) -> str:
    """Resolve or infer one of the 7 canonical 30 fps stickman action states."""
    explicit = str(beat.get("action") or "").strip().lower()
    explicit = ACTION_ALIASES.get(explicit, explicit)
    if explicit in CANONICAL_ACTIONS:
        return explicit

    pose = str(beat.get("pose") or "neutral").lower()
    prop = str(beat.get("prop_type") or "").lower()
    text = str(beat.get("text") or "").lower()

    if pose == "shocked":
        return "shocked_recoil"
    if pose == "thinking":
        return "thinking_scratch"
    if pose == "pointing":
        return "pointing_chart"
    if pose == "stressed":
        if any(k in prop or k in text for k in ("tired", "exhaust", "coffee", "battery", "ram", "guilt", "sleep", "8%", "slump")):
            return "slumped_exhausted"
        return "frantic_typing"
    if any(k in prop or k in text for k in ("highway", "drive", "commute", "walk", "stand up", "step")):
        return "walking_in"
    return "talking_explain"


def infer_entrance(beat: dict[str, Any], prev_beat: dict[str, Any] | None) -> str:
    """Infer character entrance slide direction when entering or switching stage/framing."""
    explicit = str(beat.get("entrance") or "").strip().lower()
    if explicit in {"slide_left", "slide_right", "none"}:
        return explicit
    framing = str(beat.get("framing") or "left")
    if prev_beat is None or beat.get("stage") != prev_beat.get("stage") or framing != prev_beat.get("framing"):
        return "slide_right" if framing == "right" else "slide_left"
    return "none"


def build_stage_svg(stage_name: str, act: int, dark_spotlight_side: str | None) -> str:
    """Build 1920x1080 background stage SVG (cached once per stage+act+spotlight)."""
    bg, ground = STAGE_COLORS.get(stage_name, ("#FFFFFF", "#808080"))
    parts = [f'<rect x="0" y="0" width="1920" height="1080" fill="{bg}"/>']
    if ground:
        parts.append(f'<rect x="0" y="920" width="1920" height="160" fill="{ground}"/>')
        parts.append('<line x1="0" y1="920" x2="1920" y2="920" stroke="#000000" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>')
    if dark_spotlight_side == "left":
        parts.append('<ellipse cx="445" cy="655" rx="285" ry="275" fill="#FFFFFF" stroke="#000000" stroke-width="5"/>')
    elif dark_spotlight_side == "right":
        parts.append('<ellipse cx="1475" cy="655" rx="285" ry="275" fill="#FFFFFF" stroke="#000000" stroke-width="5"/>')
    parts.append(
        f'<rect x="108" y="64" width="146" height="46" rx="10" fill="#FFFFFF" stroke="#000000" stroke-width="4"/>'
        f'<text x="181" y="96" font-family="DejaVu Sans, sans-serif" font-size="24" font-weight="900" fill="#000000" text-anchor="middle">ACT {act}</text>'
    )
    return '<svg xmlns="http://www.w3.org/2000/svg" width="1920" height="1080" viewBox="0 0 1920 1080">\n  ' + "\n  ".join(parts) + "\n</svg>"


def build_prop_layer_svg(prop_type: str, label: str) -> str:
    """Build a standalone 560x420 transparent RGBA vector prop/chart/callout SVG."""
    lbl = escape_xml(label)
    panel_fill, ink, red, tan, blue, green, grey = "#FFFFFF", "#000000", "#E53935", "#EDE0A6", "#6CA6DC", "#4CA62B", "#D9D9D9"

    if any(k in prop_type for k in ("clock", "stopwatch", "timer", "537", "9am")):
        inner = f'''<g transform="translate(90, 20)">
  <circle cx="190" cy="180" r="155" fill="{panel_fill}" stroke="{ink}" stroke-width="6"/>
  <circle cx="190" cy="180" r="132" fill="{panel_fill}" stroke="{red}" stroke-width="4"/>
  <line x1="190" y1="180" x2="190" y2="78" stroke="{ink}" stroke-width="8" stroke-linecap="round"/>
  <line x1="190" y1="180" x2="275" y2="230" stroke="{red}" stroke-width="8" stroke-linecap="round"/>
  <circle cx="190" cy="180" r="10" fill="{ink}"/>
  <rect x="45" y="315" width="290" height="58" rx="10" fill="{red}" stroke="{ink}" stroke-width="4"/>
  <text x="190" y="355" font-family="DejaVu Sans, sans-serif" font-size="32" font-weight="900" fill="#FFFFFF" text-anchor="middle">{lbl}</text>
</g>'''
    elif any(k in prop_type for k in ("highway", "traffic", "drive", "commute")):
        inner = f'''<g transform="translate(20, 45)">
  <rect x="0" y="0" width="520" height="330" rx="18" fill="{panel_fill}" stroke="{ink}" stroke-width="4"/>
  <rect x="20" y="190" width="480" height="110" fill="#808080" stroke="{ink}" stroke-width="4"/>
  <line x1="50" y1="245" x2="470" y2="245" stroke="#FFFFFF" stroke-width="6" stroke-dasharray="28 22"/>
  <path d="M 110 215 L 145 155 L 285 155 L 330 215 Z" fill="{blue}" stroke="{ink}" stroke-width="4" stroke-linejoin="round"/>
  <rect x="85" y="210" width="275" height="50" rx="10" fill="{red}" stroke="{ink}" stroke-width="4"/>
  <circle cx="145" cy="264" r="24" fill="#333333" stroke="{ink}" stroke-width="4"/>
  <circle cx="295" cy="264" r="24" fill="#333333" stroke="{ink}" stroke-width="4"/>
  <rect x="115" y="24" width="290" height="56" rx="10" fill="{ink}"/>
  <text x="260" y="62" font-family="DejaVu Sans, sans-serif" font-size="32" font-weight="900" fill="#FFFFFF" text-anchor="middle">{lbl}</text>
</g>'''
    elif any(k in prop_type for k in ("email", "inbox", "slack", "form", "reply", "draft", "receipt", "password", "mileage", "send", "hello")):
        inner = f'''<g transform="translate(50, 30)">
  <rect x="20" y="20" width="400" height="270" rx="16" fill="{panel_fill}" stroke="{ink}" stroke-width="5"/>
  <polyline points="20,30 220,165 420,30" fill="none" stroke="{ink}" stroke-width="5" stroke-linejoin="round"/>
  <line x1="70" y1="215" x2="350" y2="215" stroke="{grey}" stroke-width="10" stroke-linecap="round"/>
  <line x1="70" y1="245" x2="260" y2="245" stroke="{grey}" stroke-width="10" stroke-linecap="round"/>
  <circle cx="405" cy="36" r="34" fill="{red}" stroke="{ink}" stroke-width="4"/>
  <text x="405" y="49" font-family="DejaVu Sans, sans-serif" font-size="32" font-weight="900" fill="#FFFFFF" text-anchor="middle">!</text>
  <rect x="65" y="290" width="310" height="58" rx="10" fill="{red}" stroke="{ink}" stroke-width="4"/>
  <text x="220" y="330" font-family="DejaVu Sans, sans-serif" font-size="30" font-weight="900" fill="#FFFFFF" text-anchor="middle">{lbl}</text>
</g>'''
    elif any(k in prop_type for k in ("brain", "amygdala", "pfc", "dopamine", "rpe", "schultz", "neuron", "scale", "myth", "wire")):
        inner = f'''<g transform="translate(40, 28)">
  <rect x="0" y="0" width="480" height="350" rx="20" fill="{panel_fill}" stroke="{ink}" stroke-width="5"/>
  <circle cx="165" cy="145" r="95" fill="{tan}" stroke="{ink}" stroke-width="4"/>
  <circle cx="305" cy="145" r="85" fill="#FDECEA" stroke="{red}" stroke-width="5"/>
  <path d="M 110 145 Q 165 90 220 145" fill="none" stroke="{ink}" stroke-width="4"/>
  <path d="M 115 170 Q 165 215 215 170" fill="none" stroke="{ink}" stroke-width="4"/>
  <path d="M 260 175 L 295 115 L 330 155 L 365 95" fill="none" stroke="{red}" stroke-width="6" stroke-linecap="round" stroke-linejoin="round"/>
  <text x="165" y="275" font-family="DejaVu Sans, sans-serif" font-size="22" font-weight="800" fill="{ink}" text-anchor="middle">PFC</text>
  <text x="305" y="275" font-family="DejaVu Sans, sans-serif" font-size="22" font-weight="800" fill="{red}" text-anchor="middle">ALARM</text>
  <rect x="65" y="295" width="350" height="58" rx="10" fill="{ink}"/>
  <text x="240" y="334" font-family="DejaVu Sans, sans-serif" font-size="28" font-weight="900" fill="#FFFFFF" text-anchor="middle">{lbl}</text>
</g>'''
    elif any(k in prop_type for k in ("ram", "battery", "bar", "shrink", "recovery", "lost_focus", "fractured", "baseline", "gap_meter")):
        inner = f'''<g transform="translate(30, 65)">
  <rect x="0" y="0" width="500" height="290" rx="18" fill="{panel_fill}" stroke="{ink}" stroke-width="5"/>
  <rect x="40" y="75" width="420" height="72" rx="12" fill="{grey}" stroke="{ink}" stroke-width="4"/>
  <rect x="46" y="81" width="375" height="60" rx="8" fill="{red}"/>
  <line x1="150" y1="75" x2="150" y2="147" stroke="{ink}" stroke-width="3"/>
  <line x1="260" y1="75" x2="260" y2="147" stroke="{ink}" stroke-width="3"/>
  <line x1="370" y1="75" x2="370" y2="147" stroke="{ink}" stroke-width="3"/>
  <rect x="70" y="185" width="360" height="60" rx="10" fill="{ink}"/>
  <text x="250" y="226" font-family="DejaVu Sans, sans-serif" font-size="30" font-weight="900" fill="#FFFFFF" text-anchor="middle">{lbl}</text>
</g>'''
    elif any(k in prop_type for k in ("lock", "wall", "padlock", "resistance", "shut")):
        is_open = "open" in prop_type or "crumbled" in prop_type or "unlock" in prop_type
        fill_c = green if is_open else red
        shift_x = 32 if is_open else 0
        inner = f'''<g transform="translate(110, 28)">
  <rect x="0" y="0" width="340" height="360" rx="18" fill="{panel_fill}" stroke="{ink}" stroke-width="5"/>
  <path d="M {115+shift_x} 130 L {115+shift_x} 85 A 55 55 0 0 1 {225+shift_x} 85 L {225+shift_x} 130" fill="none" stroke="{ink}" stroke-width="14" stroke-linecap="round"/>
  <rect x="85" y="128" width="170" height="135" rx="14" fill="{fill_c}" stroke="{ink}" stroke-width="5"/>
  <circle cx="170" cy="184" r="16" fill="{ink}"/>
  <rect x="162" y="194" width="16" height="34" fill="{ink}"/>
  <rect x="25" y="286" width="290" height="54" rx="10" fill="{ink}"/>
  <text x="170" y="324" font-family="DejaVu Sans, sans-serif" font-size="28" font-weight="900" fill="#FFFFFF" text-anchor="middle">{lbl}</text>
</g>'''
    elif any(k in prop_type for k in ("laptop", "phone", "tab", "screen", "spreadsheet", "dread", "scroll", "feed", "glow")):
        inner = f'''<g transform="translate(50, 24)">
  <rect x="20" y="15" width="420" height="250" rx="14" fill="{panel_fill}" stroke="{ink}" stroke-width="5"/>
  <rect x="42" y="38" width="376" height="190" fill="#F4F6F9" stroke="{ink}" stroke-width="4"/>
  <rect x="65" y="55" width="130" height="44" rx="6" fill="{tan}" stroke="{ink}" stroke-width="3"/>
  <rect x="165" y="95" width="140" height="44" rx="6" fill="{blue}" stroke="{ink}" stroke-width="3"/>
  <rect x="250" y="140" width="145" height="50" rx="6" fill="{red}" stroke="{ink}" stroke-width="3"/>
  <polygon points="0,275 460,275 430,295 30,295" fill="{grey}" stroke="{ink}" stroke-width="4" stroke-linejoin="round"/>
  <rect x="60" y="305" width="340" height="56" rx="10" fill="{red}" stroke="{ink}" stroke-width="4"/>
  <text x="230" y="344" font-family="DejaVu Sans, sans-serif" font-size="29" font-weight="900" fill="#FFFFFF" text-anchor="middle">{lbl}</text>
</g>'''
    elif any(k in prop_type for k in ("note", "plan", "checklist", "if_then", "gate", "cue", "reset", "step", "gollwitzer", "leroy", "study", "uci", "card", "blueprint", "trio", "levers")):
        accent = green if any(k in prop_type for k in ("plan", "check", "if_then", "gate", "reset", "cue", "step")) else blue
        inner = f'''<g transform="translate(50, 35)">
  <rect x="15" y="10" width="430" height="310" rx="16" fill="{tan}" stroke="{ink}" stroke-width="5"/>
  <rect x="45" y="42" width="370" height="58" rx="10" fill="{accent}" stroke="{ink}" stroke-width="4"/>
  <text x="230" y="82" font-family="DejaVu Sans, sans-serif" font-size="30" font-weight="900" fill="#FFFFFF" text-anchor="middle">{lbl}</text>
  <circle cx="80" cy="145" r="18" fill="{green}" stroke="{ink}" stroke-width="4"/>
  <polyline points="72,145 78,152 90,138" fill="none" stroke="#FFFFFF" stroke-width="4" stroke-linecap="round"/>
  <line x1="118" y1="145" x2="375" y2="145" stroke="{ink}" stroke-width="6" stroke-linecap="round"/>
  <circle cx="80" cy="205" r="18" fill="{green}" stroke="{ink}" stroke-width="4"/>
  <polyline points="72,205 78,212 90,198" fill="none" stroke="#FFFFFF" stroke-width="4" stroke-linecap="round"/>
  <line x1="118" y1="205" x2="345" y2="205" stroke="{ink}" stroke-width="6" stroke-linecap="round"/>
  <circle cx="80" cy="265" r="18" fill="{panel_fill}" stroke="{ink}" stroke-width="4"/>
  <line x1="118" y1="265" x2="320" y2="265" stroke="{ink}" stroke-width="6" stroke-linecap="round"/>
</g>'''
    else:
        inner = f'''<g transform="translate(60, 55)">
  <rect x="0" y="0" width="440" height="310" rx="20" fill="{panel_fill}" stroke="{ink}" stroke-width="5"/>
  <rect x="35" y="45" width="370" height="125" rx="12" fill="{tan}" stroke="{ink}" stroke-width="4"/>
  <line x1="70" y1="88" x2="350" y2="88" stroke="{ink}" stroke-width="6" stroke-linecap="round"/>
  <line x1="70" y1="128" x2="275" y2="128" stroke="{red}" stroke-width="6" stroke-linecap="round"/>
  <rect x="45" y="210" width="350" height="66" rx="12" fill="{red}" stroke="{ink}" stroke-width="4"/>
  <text x="220" y="254" font-family="DejaVu Sans, sans-serif" font-size="31" font-weight="900" fill="#FFFFFF" text-anchor="middle">{lbl}</text>
</g>'''

    return f'<svg xmlns="http://www.w3.org/2000/svg" width="560" height="420" viewBox="0 0 560 420">\n{inner}\n</svg>'


def build_arrow_svg(pointing_left: bool) -> str:
    if pointing_left:
        d = "M 300 35 L 80 35 L 80 5 L 10 50 L 80 95 L 80 65 L 300 65 Z"
    else:
        d = "M 10 35 L 230 35 L 230 5 L 300 50 L 230 95 L 230 65 L 10 65 Z"
    return f'<svg xmlns="http://www.w3.org/2000/svg" width="310" height="100" viewBox="0 0 310 100"><path d="{d}" fill="#E53935" stroke="#000000" stroke-width="4" stroke-linejoin="round"/></svg>'


def rasterize_cached(svg_text: str, cache_dir: Path, prefix: str, width: int, height: int) -> Path:
    digest = hashlib.sha256(svg_text.encode("utf-8")).hexdigest()[:16]
    out_png = cache_dir / f"{prefix}_{digest}.png"
    if not out_png.exists() or out_png.stat().st_size < 256:
        cairosvg.svg2png(bytestring=svg_text.encode("utf-8"), write_to=str(out_png), output_width=width, output_height=height)
    return out_png


def decode_audio_pcm(audio_path: Path, sample_rate: int = 12000) -> np.ndarray:
    """Load WAV via soundfile or decode MP3 via ffmpeg into mono float32 PCM."""
    if audio_path.suffix.lower() == ".wav":
        samples, sr = sf.read(str(audio_path), dtype="float32")
        if samples.ndim > 1:
            samples = samples.mean(axis=1)
        if sr != sample_rate:
            step = max(1, int(round(sr / sample_rate)))
            return samples[::step]
        return samples
    res = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(audio_path), "-f", "f32le", "-ac", "1", "-ar", str(sample_rate), "-"],
        capture_output=True,
        check=True,
    )
    return np.frombuffer(res.stdout, dtype=np.float32)


def extract_rms_envelope(pcm: np.ndarray, sample_rate: int, start_sec: float, duration_sec: float, n_frames: int) -> list[float]:
    """Extract a smoothed 30 Hz RMS amplitude envelope [0.0..1.0], zeroed cleanly during silence."""
    if n_frames <= 0:
        return []
    if len(pcm) == 0:
        return [0.0] * n_frames

    hop = sample_rate / float(FPS)
    s0 = max(0, int(round(start_sec * sample_rate)))
    raw_vals: list[float] = []
    for f in range(n_frames):
        a = s0 + int(round(f * hop))
        b = s0 + int(round((f + 1) * hop))
        if a >= len(pcm):
            raw_vals.append(0.0)
            continue
        seg = pcm[a : min(len(pcm), max(a + 1, b))]
        raw_vals.append(float(np.sqrt(np.mean(seg * seg))))

    arr = np.asarray(raw_vals, dtype=np.float32)
    nonzero = arr[arr > 1e-4]
    ref = float(np.percentile(nonzero, 95)) if len(nonzero) >= 3 else float(np.max(arr))
    if ref <= 1e-4:
        return [0.0] * n_frames

    norm = np.clip(arr / ref, 0.0, 1.0)
    # Gate silent pauses strictly to 0.0 so mouth & gestures rest cleanly.
    norm[norm < 0.08] = 0.0

    smoothed: list[float] = []
    prev = 0.0
    for v in norm.tolist():
        cur = 0.48 * prev + 0.52 * v
        if cur < 0.04 and v == 0.0:
            cur = 0.0
        smoothed.append(round(cur, 4))
        prev = cur
    return smoothed


def compute_beat_envelopes(project_dir: Path, beats: list[dict[str, Any]]) -> list[list[float]]:
    """Build exact 30 Hz RMS amplitude envelopes for every beat from sentence MP3/WAV clips or narration.wav."""
    audio_dir = project_dir / "audio"
    sent_cache: dict[int, tuple[np.ndarray, float]] = {}
    narration_pcm: np.ndarray | None = None
    sample_rate = 12000

    # Group beats by sentence_id so sub-beat offsets inside a sentence clip align accurately.
    by_sent: dict[int, list[dict[str, Any]]] = {}
    for b in beats:
        sid = int(b.get("sentence_id") or 0)
        if sid > 0:
            by_sent.setdefault(sid, []).append(b)

    beat_rel_offset: dict[int, float] = {}
    for sid, grp in by_sent.items():
        grp_sorted = sorted(grp, key=lambda x: float(x["start_sec"]))
        s_start = float(grp_sorted[0]["start_sec"])
        for g in grp_sorted:
            beat_rel_offset[int(g["beat_id"])] = max(0.0, float(g["start_sec"]) - s_start)

    envelopes: list[list[float]] = []
    cum_frames = 0
    for b in beats:
        bid = int(b["beat_id"])
        start_sec = float(b["start_sec"])
        dur_sec = float(b["duration_sec"])
        end_frame = int(round((start_sec + dur_sec) * FPS))
        n_frames = max(1, end_frame - cum_frames)
        cum_frames += n_frames

        sid = int(b.get("sentence_id") or 0)
        mp3_path = audio_dir / f"sent_{sid:04d}.mp3" if sid > 0 else None
        wav_path = audio_dir / f"sent_{sid:04d}.wav" if sid > 0 else None
        clip_path = wav_path if (wav_path and wav_path.exists()) else (mp3_path if (mp3_path and mp3_path.exists()) else None)

        if clip_path is not None:
            if sid not in sent_cache:
                pcm = decode_audio_pcm(clip_path, sample_rate=sample_rate)
                sent_cache[sid] = (pcm, len(pcm) / float(sample_rate))
            pcm, _ = sent_cache[sid]
            rel_start = beat_rel_offset.get(bid, 0.0)
            env = extract_rms_envelope(pcm, sample_rate, rel_start, dur_sec, n_frames)
        else:
            if narration_pcm is None:
                narr_path = project_dir / "narration.wav"
                if not narr_path.exists():
                    narr_path = project_dir / "master_audio.wav"
                narration_pcm = decode_audio_pcm(narr_path, sample_rate=sample_rate) if narr_path.exists() else np.zeros(0, dtype=np.float32)
            env = extract_rms_envelope(narration_pcm, sample_rate, start_sec, dur_sec, n_frames)
        envelopes.append(env)

    return envelopes


def _action_pose_params(action: str, t: float, amp: float) -> dict[str, float]:
    """Compute parametric stickman joint angles & facial state for an action at time t & audio amp."""
    # Default neutral anatomy (angles in degrees; 0 = straight down for limbs, + = forward/right)
    p = {
        "torso_lean": 0.0,
        "head_tilt": 0.0,
        "sh_l": -28.0,
        "el_l": -18.0,
        "sh_r": 28.0,
        "el_r": 18.0,
        "hip_l": -15.0,
        "hip_r": 15.0,
        "body_dx": 0.0,
        "body_dy": 0.0,
        "mouth_open": 0.12 + 0.88 * amp if amp > 0.0 else 0.0,
        "smile": 0.2,
        "brow_y": 0.0,
        "brow_ang": 0.0,
        "wide_eyes": 0.0,
        "pupil_dx": 0.0,
        "pupil_dy": 0.0,
    }

    nod = 3.8 * amp * math.sin(t * 7.5) if amp > 0.0 else 0.0
    bounce = -3.2 * amp * abs(math.sin(t * 11.5)) if amp > 0.0 else 0.0
    gest = math.sin(t * 6.2) * (0.35 + 0.65 * amp) if amp > 0.0 else 0.15 * math.sin(t * 1.6)

    if action == "talking_explain":
        p["head_tilt"] = 2.5 * math.sin(t * 2.1) + nod
        p["sh_l"] = -38.0 - 18.0 * gest
        p["el_l"] = -52.0 - 22.0 * gest
        p["sh_r"] = 58.0 + 24.0 * math.sin(t * 5.3) * (0.3 + 0.7 * amp)
        p["el_r"] = 48.0 + 28.0 * math.cos(t * 6.8) * (0.3 + 0.7 * amp)
        p["body_dy"] = bounce
        p["smile"] = 0.55

    elif action == "walking_in":
        stride = math.sin(t * 7.2)
        p["torso_lean"] = 5.0
        p["head_tilt"] = 3.0 + nod * 0.6
        p["hip_l"] = -26.0 * stride
        p["hip_r"] = 26.0 * stride
        p["sh_l"] = 32.0 * stride
        p["el_l"] = 22.0
        p["sh_r"] = -32.0 * stride
        p["el_r"] = 22.0
        p["body_dy"] = -6.0 * abs(stride) + bounce * 0.5
        p["smile"] = 0.4

    elif action == "thinking_scratch":
        p["torso_lean"] = -2.0
        p["head_tilt"] = -6.0 + 2.0 * math.sin(t * 1.8) + nod * 0.5
        p["sh_l"] = -34.0
        p["el_l"] = 32.0  # hand resting toward hip
        p["sh_r"] = 66.0
        p["el_r"] = 104.0 + 8.0 * math.sin(t * 4.5)  # hand scratching chin/temple
        p["brow_y"] = -4.0
        p["brow_ang"] = -10.0
        p["pupil_dx"] = 3.0
        p["pupil_dy"] = -3.0
        p["body_dy"] = bounce * 0.5
        p["smile"] = -0.1

    elif action == "slumped_exhausted":
        drop = min(20.0, 22.0 * t)
        p["torso_lean"] = 10.0
        p["head_tilt"] = 11.0 + 2.0 * math.sin(t * 1.2) + nod * 0.4
        p["sh_l"] = -14.0
        p["el_l"] = -6.0
        p["sh_r"] = 14.0
        p["el_r"] = 6.0
        p["body_dy"] = drop + 2.0 * math.sin(t * 2.2) + bounce * 0.3
        p["brow_y"] = 3.0
        p["brow_ang"] = -14.0
        p["smile"] = -0.5

    elif action == "frantic_typing":
        shake_x = 3.8 * math.sin(t * 36.0)
        shake_y = 2.5 * math.cos(t * 29.0)
        p["torso_lean"] = 7.0
        p["head_tilt"] = 4.5 * math.sin(t * 18.0) + nod * 0.5
        p["sh_l"] = 58.0 + 14.0 * math.sin(t * 22.0)
        p["el_l"] = 42.0 + 16.0 * math.cos(t * 22.0)
        p["sh_r"] = 62.0 - 14.0 * math.sin(t * 22.0)
        p["el_r"] = 46.0 - 16.0 * math.cos(t * 22.0)
        p["body_dx"] = shake_x
        p["body_dy"] = shake_y + bounce * 0.5
        p["brow_y"] = 1.0
        p["brow_ang"] = 16.0
        p["smile"] = -0.6

    elif action == "pointing_chart":
        pulse = 8.0 * gest
        p["torso_lean"] = 3.0
        p["head_tilt"] = 2.0 * math.sin(t * 2.8) + nod
        p["sh_l"] = -30.0 - 10.0 * gest
        p["el_l"] = -28.0 - 15.0 * gest
        p["sh_r"] = 88.0 + pulse * 0.6  # extended toward chart
        p["el_r"] = 6.0 + pulse * 0.4
        p["body_dy"] = bounce
        p["smile"] = 0.45
        p["pupil_dx"] = 3.0

    elif action == "shocked_recoil":
        recoil = ease_out_cubic(min(1.0, t / 0.28))
        p["torso_lean"] = -7.0 * recoil
        p["head_tilt"] = -8.0 * recoil + 2.0 * math.sin(t * 24.0)
        p["sh_l"] = -95.0 - 18.0 * recoil
        p["el_l"] = -55.0
        p["sh_r"] = 95.0 + 18.0 * recoil
        p["el_r"] = 55.0
        p["body_dx"] = -10.0 * recoil + 3.0 * math.sin(t * 32.0)
        p["body_dy"] = bounce * 0.6
        p["wide_eyes"] = 1.0
        p["brow_y"] = -7.0
        p["mouth_open"] = max(p["mouth_open"], 0.85)
        p["smile"] = -0.3

    return p


def draw_stickman_rig(
    ctx: cairo.Context,
    cx: float,
    ground_y: float,
    scale: float,
    facing_left: bool,
    params: dict[str, float],
    global_t: float,
) -> None:
    """Draw the locked-proportion stickman rig in cairocffi with 4px #000000 rounded strokes."""
    ctx.save()
    ctx.translate(cx + params["body_dx"], ground_y + params["body_dy"])
    ctx.scale(-scale if facing_left else scale, scale)

    ctx.set_line_width(4.0)
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    ctx.set_line_join(cairo.LINE_JOIN_ROUND)

    # Hip sits at (0, -155) relative to ground feet y=0 -> legs length 155 plant feet on ground
    hip_x, hip_y = 0.0, -155.0
    leg_len = 155.0
    for hip_deg in (params["hip_l"], params["hip_r"]):
        rad = math.radians(hip_deg)
        fx = hip_x + leg_len * math.sin(rad)
        fy = hip_y + leg_len * math.cos(rad)
        ctx.set_source_rgb(0.0, 0.0, 0.0)
        ctx.move_to(hip_x, hip_y)
        ctx.line_to(fx, fy)
        ctx.stroke()

    # Torso from hip up to neck (length 167 -> neck at -322)
    t_rad = math.radians(params["torso_lean"])
    neck_x = hip_x + 167.0 * math.sin(t_rad)
    neck_y = hip_y - 167.0 * math.cos(t_rad)
    sh_x = hip_x + 130.0 * math.sin(t_rad)
    sh_y = hip_y - 130.0 * math.cos(t_rad)

    ctx.set_source_rgb(0.0, 0.0, 0.0)
    ctx.move_to(hip_x, hip_y)
    ctx.line_to(neck_x, neck_y)
    ctx.stroke()

    # Articulated 2-segment arms (upper=58, forearm=54)
    for sh_deg, el_deg in ((params["sh_l"], params["el_l"]), (params["sh_r"], params["el_r"])):
        r1 = math.radians(sh_deg + params["torso_lean"])
        ex = sh_x + 58.0 * math.sin(r1)
        ey = sh_y + 58.0 * math.cos(r1)
        r2 = r1 + math.radians(el_deg)
        hx = ex + 54.0 * math.sin(r2)
        hy = ey + 54.0 * math.cos(r2)
        ctx.move_to(sh_x, sh_y)
        ctx.line_to(ex, ey)
        ctx.line_to(hx, hy)
        ctx.stroke()

    # Head rotated cleanly around neck (radius 58, head center 58px above neck)
    ctx.save()
    ctx.translate(neck_x, neck_y)
    ctx.rotate(math.radians(params["head_tilt"]))
    hcx, hcy = 0.0, -58.0

    # White filled head circle + 4px black outline
    ctx.arc(hcx, hcy, 58.0, 0.0, 2.0 * math.pi)
    ctx.set_source_rgb(1.0, 1.0, 1.0)
    ctx.fill_preserve()
    ctx.set_source_rgb(0.0, 0.0, 0.0)
    ctx.stroke()

    # Periodic natural eye blink every ~3.1s (duration 0.14s)
    blink_phase = global_t % 3.1
    if blink_phase < 0.14:
        eye_open = max(0.06, 1.0 - math.sin(math.pi * (blink_phase / 0.14)))
    else:
        eye_open = 1.0
    if params["torso_lean"] > 8.5:  # slumped_exhausted heavy eyelids
        eye_open *= 0.45

    # Eyebrows
    by = hcy - 24.0 + params["brow_y"]
    ba = math.radians(params["brow_ang"])
    for side in (-1.0, 1.0):
        bx = side * 18.0
        dx = 10.0 * math.cos(ba)
        dy = side * 10.0 * math.sin(ba)
        ctx.move_to(bx - dx, by - dy)
        ctx.line_to(bx + dx, by + dy)
        ctx.stroke()

    # Eyes (normal dots or wide shocked rings, squashed vertically during blinks)
    ey = hcy - 7.0
    for side in (-1.0, 1.0):
        ex = side * 18.0
        if params["wide_eyes"] > 0.5:
            ctx.save()
            ctx.translate(ex, ey)
            ctx.scale(1.0, eye_open)
            ctx.arc(0.0, 0.0, 10.0, 0.0, 2.0 * math.pi)
            ctx.set_source_rgb(1.0, 1.0, 1.0)
            ctx.fill_preserve()
            ctx.set_source_rgb(0.0, 0.0, 0.0)
            ctx.stroke()
            ctx.arc(params["pupil_dx"] * 0.5, params["pupil_dy"] * 0.5, 3.5, 0.0, 2.0 * math.pi)
            ctx.fill()
            ctx.restore()
        elif eye_open < 0.25:
            ctx.move_to(ex - 7.0, ey)
            ctx.line_to(ex + 7.0, ey)
            ctx.stroke()
        else:
            ctx.save()
            ctx.translate(ex + params["pupil_dx"], ey + params["pupil_dy"])
            ctx.scale(1.0, eye_open)
            ctx.arc(0.0, 0.0, 5.2, 0.0, 2.0 * math.pi)
            ctx.fill()
            ctx.restore()

    # Mouth (audio-driven open ellipse when speaking, expressive curve when silent)
    my = hcy + 24.0
    mo = params["mouth_open"]
    if mo > 0.14:
        rx = 8.0 + 5.0 * mo
        ry = 3.0 + 11.0 * mo
        ctx.save()
        ctx.translate(0.0, my)
        ctx.scale(rx, ry)
        ctx.arc(0.0, 0.0, 1.0, 0.0, 2.0 * math.pi)
        ctx.restore()
        ctx.set_source_rgb(1.0, 1.0, 1.0)
        ctx.fill_preserve()
        ctx.set_source_rgb(0.0, 0.0, 0.0)
        ctx.stroke()
    else:
        curve = params["smile"] * 10.0
        ctx.move_to(-15.0, my)
        ctx.curve_to(-6.0, my + curve, 6.0, my + curve, 15.0, my)
        ctx.stroke()

    ctx.restore()
    ctx.restore()


def prepare_assets_and_envelopes(project_dir: Path, beats: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Render beat background PNGs once per beat/stage, cache prop/arrow PNGs, and compute 30 Hz RMS audio sync."""
    t0 = time.time()
    scenes_dir = project_dir / "scenes"
    cache_dir = project_dir / "cache"
    scenes_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    arrow_right_png = rasterize_cached(build_arrow_svg(False), cache_dir, "arrow_r", 310, 100)
    arrow_left_png = rasterize_cached(build_arrow_svg(True), cache_dir, "arrow_l", 310, 100)
    envelopes = compute_beat_envelopes(project_dir, beats)

    enriched: list[dict[str, Any]] = []
    prev_beat: dict[str, Any] | None = None
    unique_stages = set()
    unique_props = set()

    for b, env in zip(beats, envelopes):
        bid = int(b["beat_id"])
        action = normalize_action_tag(b)
        entrance = infer_entrance(b, prev_beat)
        framing = str(b.get("framing") or "left")
        stage = str(b.get("stage") or "stage_white_grey")
        act = int(b.get("act") or 1)
        dark_bg = stage == "stage_space_navy"
        spotlight_side = ("right" if framing == "right" else "left") if dark_bg else None

        stage_svg_txt = build_stage_svg(stage, act, spotlight_side)
        stage_png = rasterize_cached(stage_svg_txt, cache_dir, f"stage_{stage}_a{act}", 1920, 1080)
        unique_stages.add(stage_png.name)

        # Link/materialize per-beat 1920x1080 background PNG once per beat without wasting disk/time
        beat_bg_png = scenes_dir / f"beat_{bid:04d}_bg.png"
        if not beat_bg_png.exists():
            try:
                os.link(stage_png, beat_bg_png)
            except OSError:
                shutil.copyfile(stage_png, beat_bg_png)

        prop_svg_txt = build_prop_layer_svg(str(b.get("prop_type") or "card"), str(b.get("label") or ""))
        prop_png = rasterize_cached(prop_svg_txt, cache_dir, "prop", 560, 420)
        unique_props.add(prop_png.name)

        item = {
            **b,
            "action": action,
            "prev_action": prev_beat["action"] if prev_beat else action,
            "entrance": entrance,
            "bg_png": str(beat_bg_png),
            "stage_png": str(stage_png),
            "prop_png": str(prop_png),
            "arrow_png": str(arrow_left_png if framing == "right" else arrow_right_png) if framing in {"left", "right"} else None,
            "rms_env": env,
        }
        enriched.append(item)
        prev_beat = item

    elapsed = time.time() - t0
    print(
        f"Prepared {len(enriched)} 30fps beats + RMS envelopes in {elapsed:.2f}s "
        f"(cache: {len(unique_stages)} stages, {len(unique_props)} props)",
        flush=True,
    )
    return enriched


def _render_segment_worker(args: tuple[int, list[dict[str, Any]], str, int]) -> tuple[int, str, float, int]:
    """Worker process: render one full segment at true 30 fps via cairocffi piped to FFmpeg."""
    seg_idx, grp, seg_dir_str, ffmpeg_threads = args
    seg_dir = Path(seg_dir_str)
    out_seg = seg_dir / f"seg_{seg_idx:02d}.mp4"
    tmp_seg = seg_dir / f"seg_{seg_idx:02d}.tmp.mp4"

    surf_cache: dict[str, cairo.ImageSurface] = {}

    def get_surface(path_str: str) -> cairo.ImageSurface:
        s = surf_cache.get(path_str)
        if s is None:
            s = cairo.ImageSurface.create_from_png(path_str)
            surf_cache[path_str] = s
        return s

    frame_surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, 1920, 1080)
    ctx = cairo.Context(frame_surf)

    cmd = [
        "ffmpeg", "-y",
        "-threads", str(ffmpeg_threads),
        "-f", "rawvideo", "-pix_fmt", "bgr0", "-s", "1920x1080", "-r", str(FPS),
        "-i", "-",
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "23", "-pix_fmt", "yuv420p",
        str(tmp_seg),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    total_frames = 0
    try:
        for b in grp:
            bg_surf = get_surface(b["stage_png"])
            prop_surf = get_surface(b["prop_png"])
            arr_surf = get_surface(b["arrow_png"]) if b.get("arrow_png") else None

            framing = str(b.get("framing") or "left")
            facing_left = framing == "right"
            action = b["action"]
            prev_action = b["prev_action"]
            entrance = b["entrance"]
            env: list[float] = b["rms_env"]
            n_frames = len(env)
            dur = max(0.05, n_frames / float(FPS))
            beat_global_start = float(b["start_sec"])

            if framing == "right":
                char_cx, ground_y, scale = 1475.0, 920.0, 1.0
                prop_x, prop_y, prop_dir = 360.0, 265.0, -1.0
                arr_x, arr_y = 900.0, 445.0
            elif framing == "closeup":
                char_cx, ground_y, scale = 445.0, 955.0, 1.24
                prop_x, prop_y, prop_dir = 980.0, 255.0, 1.0
                arr_x, arr_y = 0.0, 0.0
            elif framing == "wide":
                char_cx, ground_y, scale = 380.0, 920.0, 0.85
                prop_x, prop_y, prop_dir = 920.0, 265.0, 1.0
                arr_x, arr_y = 0.0, 0.0
            else:
                char_cx, ground_y, scale = 445.0, 920.0, 1.0
                prop_x, prop_y, prop_dir = 980.0, 265.0, 1.0
                arr_x, arr_y = 665.0, 445.0

            for f_i in range(n_frames):
                t = f_i / float(FPS)
                global_t = beat_global_start + t
                amp = env[f_i]

                # 1. Blit opaque cached 1920x1080 background layer (zero alpha math)
                ctx.set_operator(cairo.OPERATOR_SOURCE)
                ctx.set_source_surface(bg_surf, 0.0, 0.0)
                ctx.paint()
                ctx.set_operator(cairo.OPERATOR_OVER)

                # 2. Prop/chart layer with smooth 30 fps cosine slide + scale easing
                pe = cosine_ease(t / 0.34)
                ps = lerp(0.84, 1.0, pe)
                px = prop_x + prop_dir * (1.0 - pe) * 190.0
                py = prop_y + (1.0 - pe) * 28.0
                ctx.save()
                ctx.translate(px + 280.0, py + 210.0)
                ctx.scale(ps, ps)
                ctx.translate(-280.0, -210.0)
                ctx.set_source_surface(prop_surf, 0.0, 0.0)
                ctx.paint()
                ctx.restore()

                # 3. Directional arrow slide-in (t = 0.08s..0.40s)
                if arr_surf is not None and t >= 0.08:
                    ae = cosine_ease((t - 0.08) / 0.32)
                    ax = arr_x - prop_dir * (1.0 - ae) * 140.0
                    ctx.save()
                    ctx.translate(ax + 155.0, arr_y + 50.0)
                    ctx.scale(lerp(0.75, 1.0, ae), lerp(0.75, 1.0, ae))
                    ctx.translate(-155.0, -50.0)
                    ctx.set_source_surface(arr_surf, 0.0, 0.0)
                    ctx.paint()
                    ctx.restore()

                # 4. Stickman rig pose evaluation + smooth 0.25s transition + entrance slide
                cur_p = _action_pose_params(action, t, amp)
                if entrance == "none" and prev_action != action and t < 0.25:
                    prev_p = _action_pose_params(prev_action, t, 0.0)
                    blend = cosine_ease(t / 0.25)
                    params = {k: lerp(prev_p[k], cur_p[k], blend) for k in cur_p}
                else:
                    params = cur_p

                ent_dx = 0.0
                if entrance == "slide_left" and t < 0.40:
                    ent_dx = -340.0 * (1.0 - cosine_ease(t / 0.40))
                elif entrance == "slide_right" and t < 0.40:
                    ent_dx = 340.0 * (1.0 - cosine_ease(t / 0.40))

                draw_stickman_rig(
                    ctx=ctx,
                    cx=char_cx + ent_dx,
                    ground_y=ground_y,
                    scale=scale,
                    facing_left=facing_left,
                    params=params,
                    global_t=global_t,
                )

                frame_surf.flush()
                proc.stdin.write(frame_surf.get_data())
                total_frames += 1

        proc.stdin.close()
        stderr_bytes = proc.stderr.read() if proc.stderr else b""
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"FFmpeg failed on seg_{seg_idx:02d}: {stderr_bytes.decode('utf-8', 'ignore')[-500:]}")
    except Exception:
        proc.kill()
        proc.wait()
        if tmp_seg.exists():
            tmp_seg.unlink()
        raise

    tmp_seg.replace(out_seg)
    return seg_idx, str(out_seg), total_frames / float(FPS), len(grp)


def group_into_segments(beats: list[dict[str, Any]], target_seg_sec: float = 55.0) -> list[list[dict[str, Any]]]:
    groups: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    cur_dur = 0.0
    for b in beats:
        cur.append(b)
        cur_dur += float(b["duration_sec"])
        if cur_dur >= target_seg_sec:
            groups.append(cur)
            cur = []
            cur_dur = 0.0
    if cur:
        groups.append(cur)
    return groups


def render_segments(project_dir: Path, enriched_beats: list[dict[str, Any]], workers: int | None = None) -> list[Path]:
    seg_dir = project_dir / "segments"
    seg_dir.mkdir(parents=True, exist_ok=True)
    groups = group_into_segments(enriched_beats, target_seg_sec=55.0)
    total = len(groups)

    qa_res = subprocess.run(
        [sys.executable, str(BASE_DIR / "scripts/qa_check.py"), "--segments-dir", str(seg_dir), "--total-segments", str(total)],
        capture_output=True, text=True, check=True,
    )
    qa_info = json.loads(qa_res.stdout)["checkpoint"]
    resume_idx = int(qa_info["resume_from_index"])
    print(f"Segment checkpoint check: {qa_info['completed_count']}/{total} valid; resuming at seg_{resume_idx:02d}.mp4", flush=True)

    seg_paths = [seg_dir / f"seg_{i:02d}.mp4" for i in range(1, total + 1)]
    pending = [(idx, groups[idx - 1]) for idx in range(resume_idx, total + 1)]
    if not pending:
        return seg_paths

    cpu_count = os.cpu_count() or 2
    max_workers = max(1, min(workers or cpu_count, len(pending)))
    ffmpeg_threads = 0 if max_workers == 1 else max(1, cpu_count // max_workers)
    print(f"Rendering {len(pending)} segments across {max_workers} worker(s) (CPUs={cpu_count}, ffmpeg_threads={ffmpeg_threads})...", flush=True)

    t0 = time.time()
    tasks = [(idx, grp, str(seg_dir), ffmpeg_threads) for idx, grp in pending]
    if max_workers == 1:
        for task in tasks:
            s_idx, _, s_dur, n_beats = _render_segment_worker(task)
            print(f"Rendered segment {s_idx}/{total}: seg_{s_idx:02d}.mp4 ({s_dur:.2f}s, {n_beats} 30fps beats)", flush=True)
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as pool:
            futures = [pool.submit(_render_segment_worker, task) for task in tasks]
            for fut in concurrent.futures.as_completed(futures):
                s_idx, _, s_dur, n_beats = fut.result()
                print(f"Rendered segment {s_idx}/{total}: seg_{s_idx:02d}.mp4 ({s_dur:.2f}s, {n_beats} 30fps beats)", flush=True)

    print(f"All pending segments rendered in {time.time() - t0:.2f}s", flush=True)
    return seg_paths


def mux_final_video(project_dir: Path, slug: str, seg_paths: list[Path], out_dir: Path) -> Path:
    concat_list = project_dir / "segments/all_segments.txt"
    concat_list.write_text("".join(f"file '{p}'\n" for p in seg_paths), encoding="utf-8")
    video_only = project_dir / "video_only.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-threads", "0", "-f", "concat", "-safe", "0", "-i", str(concat_list),
        "-c", "copy", str(video_only),
    ], check=True, capture_output=True, text=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    final_mp4 = out_dir / f"{slug}_final.mp4"
    master_wav = project_dir / "master_audio.wav"
    subprocess.run([
        "ffmpeg", "-y", "-threads", "0",
        "-i", str(video_only),
        "-i", str(master_wav),
        "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest",
        str(final_mp4),
    ], check=True, capture_output=True, text=True)
    print(f"Muxed final video: {final_mp4}", flush=True)
    return final_mp4


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="True 30 fps cairocffi stickman renderer with RMS audio sync & multiprocessing.")
    parser.add_argument("--slug", required=True, help="Project slug inside ~/youtube-channel/projects/<slug>/")
    parser.add_argument("--project-dir", type=Path, help="Override project directory path")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--workers", type=int, help="Override multiprocessing worker count (default: os.cpu_count())")
    parser.add_argument("--assets-only", action="store_true", help="Prepare background/prop PNGs & RMS envelopes without FFmpeg encode")
    parser.add_argument("--force-segments", action="store_true", help="Clear existing segments before rendering")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    project_dir = args.project_dir or (BASE_DIR / "projects" / args.slug)
    beats_path = project_dir / "beats.json"
    beats_data = json.loads(beats_path.read_text(encoding="utf-8"))

    enriched = prepare_assets_and_envelopes(project_dir, beats_data["beats"])
    beats_data["beats"] = [
        {k: v for k, v in b.items() if k not in {"stage_png", "prop_png", "arrow_png", "rms_env"}}
        for b in enriched
    ]
    beats_path.write_text(json.dumps(beats_data, indent=2) + "\n", encoding="utf-8")

    if args.assets_only:
        return

    if args.force_segments:
        shutil.rmtree(project_dir / "segments", ignore_errors=True)

    seg_paths = render_segments(project_dir, enriched, workers=args.workers)
    mux_final_video(project_dir, args.slug, seg_paths, args.output_dir)

    subprocess.run([
        sys.executable, str(BASE_DIR / "scripts/qa_check.py"), "--slug", args.slug
    ], check=True)


if __name__ == "__main__":
    main()
