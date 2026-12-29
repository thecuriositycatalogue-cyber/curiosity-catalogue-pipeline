#!/usr/bin/env python3
"""True 30 fps cairocffi hand-drawn stickman renderer with rotating scene layouts & RMS audio sync."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import cairocffi as cairo
import cairosvg
import numpy as np
from PIL import Image
import soundfile as sf

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import generate_captions as gc  # noqa: E402
import hand_drawn as hd  # noqa: E402

BASE_DIR = SCRIPT_DIR.parent
DEFAULT_OUTPUT_DIR = BASE_DIR / "output"
FPS = 30

STAGE_PALETTES: dict[str, dict[str, str | None]] = {
    "stage_white_grey": {
        "bg": hd.WARM_PAPER,
        "ground": hd.GROUND_WARM,
        "glow": hd.ACCENT_AMBER,
        "ink": hd.INK,
        "dark": "0",
    },
    "stage_white_green": {
        "bg": hd.WARM_PAPER,
        "ground": "#9EC78E",
        "glow": hd.ACCENT_GREEN,
        "ink": hd.INK,
        "dark": "0",
    },
    "stage_white_tan": {
        "bg": hd.WARM_CREAM,
        "ground": "#D2B88C",
        "glow": hd.ACCENT_AMBER,
        "ink": hd.INK,
        "dark": "0",
    },
    "stage_sky": {
        "bg": "#D9EAF7",
        "ground": "#84B86F",
        "glow": hd.ACCENT_CYAN,
        "ink": hd.INK,
        "dark": "0",
    },
    "stage_space_navy": {
        "bg": hd.MOODY_NAVY,
        "ground": hd.GROUND_DARK,
        "glow": hd.ACCENT_CYAN,
        "ink": "#F4F6FA",
        "dark": "1",
    },
}

SCENE_LAYOUTS = (
    "full_scene_action",
    "closeup_reaction",
    "big_stat",
    "simple_chart",
    "contrast_verdict",
    "giant_metaphor",
)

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


def normalize_action_tag(beat: dict[str, Any]) -> str:
    """Resolve or infer one of the 7 canonical 30 fps stickman action states."""
    explicit = str(beat.get("action") or "").strip().lower()
    explicit = ACTION_ALIASES.get(explicit, explicit)
    if explicit in CANONICAL_ACTIONS:
        return explicit

    # Full-body acting (scripts/action_director.py "film crew") wins over the
    # legacy pose field: a recoiling/facepalm beat must act, not talk.
    acting = beat.get("acting") if isinstance(beat.get("acting"), dict) else {}
    if acting:
        stance = str(acting.get("stance") or "").lower()
        loco = str(acting.get("locomotion") or "").lower()
        arm_r = str(acting.get("arm_right") or "").lower()
        arm_l = str(acting.get("arm_left") or "").lower()
        if stance == "slumped":
            return "slumped_exhausted"
        if stance == "recoiling" or "facepalm" in (arm_l, arm_r):
            return "shocked_recoil"
        if stance == "walking" or loco.startswith("walk") or loco == "pace":
            return "walking_in"
        if "head_scratch" in (arm_l, arm_r):
            return "thinking_scratch"
        if "point_prop" in (arm_l, arm_r):
            return "pointing_chart"
        if loco == "step_back":
            return "shocked_recoil"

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


def _candidate_layouts_for_beat(beat: dict[str, Any]) -> list[str]:
    """Rank the 6 hand-drawn layouts by semantic fit for a beat."""
    prop = str(beat.get("prop_type") or "").lower()
    label = str(beat.get("label") or "").strip()
    text = str(beat.get("text") or "").lower()
    action = normalize_action_tag(beat)
    framing = str(beat.get("framing") or "").lower()
    joined = f"{prop} {label.lower()} {text}"

    scores: dict[str, int] = {layout: 0 for layout in SCENE_LAYOUTS}

    if any(k in joined for k in ("vs", "myth", "instead", "wrong", "right", "if_then", "plan", "reset", "fix", "check", "not weakness", "not laziness")):
        scores["contrast_verdict"] += 5
    if any(k in joined for k in ("chart", "graph", "curve", "timeline", "bar", "scale", "rpe", "schultz", "leroy", "uci", "baseline", "recovery", "spike", "drop", "ram", "battery", "gap_meter")):
        scores["simple_chart"] += 5
    if any(k in joined for k in ("monster", "shadow", "wall", "lock", "padlock", "bucket", "overflow", "giant", "weight", "pressure", "trap", "freeze", "mountain")):
        scores["giant_metaphor"] += 5
    if re.search(r"\d", label) or any(k in joined for k in ("seconds", "years", "percent", "%", "$", "miles", "5:00", "2 am", "99%", "47")):
        scores["big_stat"] += 4
    if framing == "closeup" or action in {"shocked_recoil", "thinking_scratch"} or any(k in joined for k in ("cry", "tear", "eye", "alarm", "amygdala", "shock", "panic")):
        scores["closeup_reaction"] += 4
    if any(k in joined for k in ("desk", "laptop", "bed", "2am", "sleep", "highway", "drive", "commute", "campfire", "coffee", "email", "inbox", "office", "home")):
        scores["full_scene_action"] += 5
    elif action in {"walking_in", "frantic_typing", "slumped_exhausted"}:
        scores["full_scene_action"] += 2

    if action == "pointing_chart":
        scores["simple_chart"] += 2
        scores["big_stat"] += 1

    # Tie-break deterministically by beat_id rotation so even neutral beats vary cleanly.
    bid = int(beat.get("beat_id") or 1)
    ordered = sorted(
        SCENE_LAYOUTS,
        key=lambda lay: (-scores[lay], (SCENE_LAYOUTS.index(lay) - bid) % len(SCENE_LAYOUTS)),
    )
    return ordered


def infer_scene_layout(beat: dict[str, Any], prev_layout: str | None) -> str:
    """Choose one of the 6 rotating scene layouts without ever repeating two consecutive layouts."""
    explicit = str(beat.get("layout") or "").strip().lower()
    if explicit in SCENE_LAYOUTS and explicit != prev_layout:
        return explicit

    candidates = _candidate_layouts_for_beat(beat)
    for cand in candidates:
        if cand != prev_layout:
            return cand
    return candidates[0]


def infer_entrance(beat: dict[str, Any], prev_beat: dict[str, Any] | None, layout: str) -> str:
    """Infer subtle character entrance slide when scene layout or stage shifts."""
    explicit = str(beat.get("entrance") or "").strip().lower()
    if explicit in {"slide_left", "slide_right", "none"}:
        return explicit
    if layout in {"closeup_reaction", "big_stat", "contrast_verdict"}:
        return "none"
    framing = str(beat.get("framing") or "left")
    if prev_beat is None or beat.get("stage") != prev_beat.get("stage"):
        return "slide_right" if framing == "right" else "slide_left"
    return "none"


def _clean_callout_words(label: str, fallback_text: str, max_words: int = 4) -> str:
    raw = label.strip()
    if not raw:
        words = re.findall(r"[A-Za-z0-9$%:\-]+", fallback_text)
        raw = " ".join(words[:max_words]) if words else "KEY SHIFT"
    parts = raw.split()
    return " ".join(parts[:max_words]).upper()


def _wrap_callout_lines(text: str, max_chars: int = 12) -> list[str]:
    words = text.split()
    if not words:
        return [""]
    lines: list[str] = []
    cur = words[0]
    for w in words[1:]:
        if len(cur) + 1 + len(w) <= max_chars:
            cur = f"{cur} {w}"
        else:
            lines.append(cur)
            cur = w
    lines.append(cur)
    return lines[:2]


def build_stage_svg(stage_name: str, layout: str, focal_color: str | None = None) -> str:
    """Build 1920x1080 hand-drawn background stage SVG with focal glow (no ACT pill)."""
    pal = STAGE_PALETTES.get(stage_name, STAGE_PALETTES["stage_white_grey"])
    bg = str(pal["bg"])
    ground = pal["ground"]
    dark_bg = pal["dark"] == "1"
    glow_color = focal_color or str(pal["glow"] or hd.ACCENT_AMBER)
    ink = "#F4F6FA" if dark_bg else hd.INK

    glow_cx, glow_cy = "58%", "44%"
    if layout == "closeup_reaction":
        glow_cx, glow_cy = "38%", "46%"
    elif layout == "big_stat":
        glow_cx, glow_cy = "52%", "42%"
    elif layout == "contrast_verdict":
        glow_cx, glow_cy = "50%", "48%"

    parts: list[str] = [
        f'<defs>{hd.focal_glow_def("stageGlow", glow_color, peak_opacity=0.34 if dark_bg else 0.24)}</defs>',
        f'<rect x="0" y="0" width="1920" height="1080" fill="{bg}"/>',
        f'<ellipse cx="{glow_cx}" cy="{glow_cy}" rx="680" ry="440" fill="url(#stageGlow)"/>',
    ]

    # Subtle hand-drawn paper grain / horizon line (omitted in closeup/contrast for clean framing)
    if ground and layout not in {"closeup_reaction", "contrast_verdict"}:
        ground_pts = [(-12.0, 920.0), (1932.0, 920.0), (1932.0, 1094.0), (-12.0, 1094.0)]
        parts.append(hd.wobbly_polygon(ground_pts, fill=str(ground), stroke="none", width=0.0, wobble=2.8, seed=f"g_{stage_name}"))
        parts.append(hd.wobbly_line(0.0, 920.0, 1920.0, 920.0, stroke=ink, width=5.0, wobble=2.5, seed=f"hl_{stage_name}"))

    return '<svg xmlns="http://www.w3.org/2000/svg" width="1920" height="1080" viewBox="0 0 1920 1080">\n  ' + "\n  ".join(parts) + "\n</svg>"


def _build_full_scene_env(prop_type: str, label: str, dark_bg: bool, seed: str) -> str:
    """Full-scene hand-drawn environment elements placed directly on the 1920x1080 stage."""
    ink = "#F4F6FA" if dark_bg else hd.INK
    paper = "#213054" if dark_bg else "#FFFFFF"
    p = prop_type.lower()
    parts: list[str] = []

    if any(k in p for k in ("bed", "sleep", "night", "2am", "3am")):
        # Bedroom at 2 AM: moonlight window + glowing bedside clock + bed frame
        parts.append(hd.wobbly_rect(1280, 130, 320, 260, fill="#1E3563", stroke=ink, width=6.0, seed=f"{seed}_win"))
        parts.append(hd.wobbly_line(1440, 130, 1440, 390, stroke=ink, width=4.5, seed=f"{seed}_wm1"))
        parts.append(hd.wobbly_line(1280, 260, 1600, 260, stroke=ink, width=4.5, seed=f"{seed}_wm2"))
        parts.append(hd.wobbly_circle(1360, 200, 34, fill="#FBE58C", stroke=ink, width=3.5, seed=f"{seed}_moon"))
        parts.append(hd.wobbly_rect(760, 740, 620, 180, fill="#C69C6D", stroke=ink, width=6.0, seed=f"{seed}_bed"))
        parts.append(hd.wobbly_rect(795, 690, 175, 60, fill=paper, stroke=ink, width=5.0, seed=f"{seed}_pil"))
        parts.append(hd.draw_icon_svg("clock", 1560, 690, size=150, dark_bg=dark_bg, seed=f"{seed}_clk"))
    elif any(k in p for k in ("highway", "traffic", "drive", "commute", "mile")):
        # Winding hand-drawn road + car + skyline
        parts.append(hd.wobbly_polygon([(740, 920), (1180, 560), (1380, 560), (1680, 920)], fill="#6C727F", stroke=ink, width=5.5, seed=f"{seed}_road"))
        parts.append(hd.wobbly_line(1240, 595, 1180, 880, stroke="#FAF6EE", width=7.0, dash="26 22", seed=f"{seed}_rline"))
        parts.append(hd.wobbly_polygon([(920, 830), (990, 750), (1220, 750), (1290, 830)], fill=hd.ACCENT_BLUE, stroke=ink, width=5.5, seed=f"{seed}_car"))
        parts.append(hd.wobbly_rect(880, 825, 450, 72, fill=hd.ACCENT_RED, stroke=ink, width=5.5, seed=f"{seed}_cb"))
        parts.append(hd.wobbly_circle(970, 900, 32, fill="#2A2E37", stroke=ink, width=5.0, seed=f"{seed}_w1"))
        parts.append(hd.wobbly_circle(1240, 900, 32, fill="#2A2E37", stroke=ink, width=5.0, seed=f"{seed}_w2"))
    elif any(k in p for k in ("campfire", "tribe", "ancient", "survival", "predator", "evol")):
        # Ancient campfire & stars
        for sx, sy in ((920, 160), (1140, 110), (1490, 175), (1680, 240)):
            parts.append(hd.wobbly_circle(sx, sy, 6, fill="#FBE58C", stroke="none", width=0.0, seed=f"{seed}_st{sx}"))
        parts.append(hd.wobbly_polygon([(1150, 920), (1225, 730), (1285, 810), (1345, 710), (1410, 920)], fill=hd.ACCENT_AMBER, stroke=ink, width=5.5, seed=f"{seed}_fire"))
        parts.append(hd.wobbly_polygon([(1210, 920), (1260, 795), (1315, 855), (1350, 920)], fill=hd.ACCENT_RED, stroke=ink, width=4.0, seed=f"{seed}_fire2"))
        parts.append(hd.wobbly_line(1110, 915, 1450, 900, stroke="#6B4423", width=16.0, seed=f"{seed}_log1"))
    elif any(k in p for k in ("coffee", "cup", "spoon", "tea")):
        # Kitchen counter + spilled coffee cup & puddle
        parts.append(hd.wobbly_rect(860, 680, 740, 40, fill="#C69C6D", stroke=ink, width=5.5, seed=f"{seed}_cnt"))
        parts.append(hd.wobbly_line(930, 720, 930, 920, stroke=ink, width=6.5, seed=f"{seed}_cl1"))
        parts.append(hd.wobbly_line(1520, 720, 1520, 920, stroke=ink, width=6.5, seed=f"{seed}_cl2"))
        parts.append(hd.draw_icon_svg("coffee", 1180, 585, size=240, dark_bg=dark_bg, seed=f"{seed}_cof"))
    else:
        # Glowing desk + laptop + ambient mug (default relatable scene)
        parts.append(hd.wobbly_rect(830, 690, 780, 42, fill="#C69C6D", stroke=ink, width=5.5, seed=f"{seed}_dsk"))
        parts.append(hd.wobbly_line(890, 732, 890, 920, stroke=ink, width=7.0, seed=f"{seed}_dl1"))
        parts.append(hd.wobbly_line(1540, 732, 1540, 920, stroke=ink, width=7.0, seed=f"{seed}_dl2"))
        parts.append(hd.wobbly_polygon([(990, 690), (1055, 505), (1365, 505), (1315, 690)], fill="#E9F2FA", stroke=ink, width=5.5, seed=f"{seed}_scr"))
        parts.append(hd.wobbly_line(965, 690, 1345, 690, stroke=ink, width=9.0, seed=f"{seed}_base"))
        parts.append(hd.draw_icon_svg(prop_type, 1495, 595, size=145, dark_bg=dark_bg, seed=f"{seed}_prop"))

    if label.strip():
        lbl = _clean_callout_words(label, label, max_words=3)
        parts.append(hd.marker_text(1240, 200, lbl, size=64, fill=ink, rotate=-1.5))
        parts.append(hd.marker_underline(1240, 218, min(520.0, max(200.0, len(lbl) * 34.0)), color=hd.ACCENT_AMBER, seed=f"{seed}_ul"))

    return "\n".join(parts)


def _build_big_stat_overlay(prop_type: str, label: str, text: str, dark_bg: bool, seed: str) -> str:
    """Massive 2-4 word handwritten marker callout + one crisp hand-drawn icon."""
    ink = "#F4F6FA" if dark_bg else hd.INK
    callout = _clean_callout_words(label, text, max_words=4)
    lines = _wrap_callout_lines(callout, max_chars=11)
    parts: list[str] = []

    y_base = 350.0 if len(lines) == 1 else 290.0
    for idx, ln in enumerate(lines):
        color = hd.ACCENT_AMBER if (dark_bg and idx == 0) else (hd.ACCENT_RED if idx == 0 and any(ch.isdigit() for ch in ln) else ink)
        parts.append(hd.marker_text(1120.0, y_base + idx * 145.0, ln, size=126 if len(ln) <= 10 else 102, fill=color, rotate=-1.4))

    ul_y = y_base + (len(lines) - 1) * 145.0 + 28.0
    parts.append(hd.marker_underline(1120.0, ul_y, min(680.0, max(260.0, len(lines[-1]) * 56.0)), color=hd.ACCENT_CYAN if dark_bg else hd.ACCENT_AMBER, thickness=14.0, seed=f"{seed}_stat_ul"))
    parts.append(hd.draw_icon_svg(prop_type or text, 1120.0, 680.0, size=270.0, dark_bg=dark_bg, seed=f"{seed}_stat_ic"))
    return "\n".join(parts)


def _build_simple_chart_overlay(prop_type: str, label: str, text: str, dark_bg: bool, seed: str) -> str:
    """Full-canvas hand-drawn timeline, curve, or before/after bar comparison (zero card box)."""
    ink = "#F4F6FA" if dark_bg else hd.INK
    callout = _clean_callout_words(label, text, max_words=4)
    p = f"{prop_type} {text}".lower()
    parts: list[str] = [
        hd.marker_text(1180.0, 175.0, callout, size=68, fill=ink, rotate=-1.0),
        hd.marker_underline(1180.0, 195.0, min(580.0, max(240.0, len(callout) * 35.0)), color=hd.ACCENT_AMBER, seed=f"{seed}_ch_ul"),
    ]

    if any(k in p for k in ("ram", "battery", "percent", "99%", "full", "pie", "bucket", "load")):
        # Hand-drawn capacity bar / meter without boxed border
        parts.append(hd.wobbly_rect(760, 420, 860, 130, fill="none", stroke=ink, width=7.0, seed=f"{seed}_bar_o"))
        parts.append(hd.wobbly_rect(774, 434, 760, 102, fill=hd.ACCENT_RED, stroke="none", width=0.0, seed=f"{seed}_bar_f"))
        for tick_x in (975, 1190, 1405):
            parts.append(hd.wobbly_line(tick_x, 420, tick_x, 550, stroke=ink, width=4.0, seed=f"{seed}_tk{tick_x}"))
        parts.append(hd.marker_text(1190.0, 640.0, "OVERLOAD LIMIT", size=44, fill=hd.ACCENT_RED))
    elif any(k in p for k in ("bar", "before", "after", "compare", "recovery", "gap", "shrink")):
        # Hand-drawn Before / After bar comparison
        parts.append(hd.wobbly_line(780, 740, 1620, 740, stroke=ink, width=6.5, seed=f"{seed}_ax"))
        parts.append(hd.wobbly_line(780, 290, 780, 740, stroke=ink, width=6.5, seed=f"{seed}_ay"))
        parts.append(hd.wobbly_rect(910, 340, 190, 400, fill=hd.ACCENT_RED, stroke=ink, width=5.5, seed=f"{seed}_b1"))
        parts.append(hd.wobbly_rect(1280, 560, 190, 180, fill=hd.ACCENT_GREEN, stroke=ink, width=5.5, seed=f"{seed}_b2"))
        parts.append(hd.marker_text(1005.0, 815.0, "OLD", size=44, fill=ink))
        parts.append(hd.marker_text(1375.0, 815.0, "NEW", size=44, fill=hd.ACCENT_GREEN))
    else:
        # Hand-drawn spike & drop curve / timeline
        parts.append(hd.wobbly_line(740, 730, 1660, 730, stroke=ink, width=6.5, seed=f"{seed}_tx"))
        parts.append(hd.wobbly_line(740, 290, 740, 730, stroke=ink, width=6.5, seed=f"{seed}_ty"))
        parts.append(hd.wobbly_polygon([(760, 640), (960, 430), (1140, 340)], fill="none", stroke=hd.ACCENT_RED, width=11.0, closed=False, seed=f"{seed}_c1"))
        parts.append(hd.wobbly_polygon([(1140, 340), (1340, 560), (1600, 610)], fill="none", stroke=hd.ACCENT_GREEN, width=11.0, closed=False, seed=f"{seed}_c2"))
        parts.append(hd.wobbly_circle(1140, 340, 22, fill=hd.ACCENT_AMBER, stroke=ink, width=5.0, seed=f"{seed}_pk"))
        parts.append(hd.marker_text(1140.0, 295.0, "PEAK", size=38, fill=hd.ACCENT_RED))

    return "\n".join(parts)


def _build_contrast_verdict_overlay(label: str, text: str, dark_bg: bool, seed: str) -> str:
    """Bold hand-drawn red X vs. green checkmark contrast."""
    ink = "#F4F6FA" if dark_bg else hd.INK
    parts: list[str] = [
        hd.wobbly_line(960, 150, 960, 560, stroke=ink, width=5.0, dash="20 16", seed=f"{seed}_div"),
        # Left: Big hand-drawn Red X
        hd.wobbly_line(340, 270, 620, 550, stroke=hd.ACCENT_RED, width=26.0, wobble=4.0, seed=f"{seed}_x1"),
        hd.wobbly_line(620, 270, 340, 550, stroke=hd.ACCENT_RED, width=26.0, wobble=4.0, seed=f"{seed}_x2"),
        hd.marker_text(480.0, 665.0, "THE TRAP", size=62, fill=hd.ACCENT_RED, rotate=-1.5),
        # Right: Big hand-drawn Green Checkmark
        hd.wobbly_polygon([(1260, 425), (1375, 540), (1610, 265)], fill="none", stroke=hd.ACCENT_GREEN, width=26.0, wobble=3.8, closed=False, seed=f"{seed}_chk"),
        hd.marker_text(1440.0, 665.0, "THE FIX", size=62, fill=hd.ACCENT_GREEN, rotate=1.2),
    ]
    if label.strip():
        lbl = _clean_callout_words(label, text, max_words=3)
        parts.append(hd.marker_text(960.0, 110.0, lbl, size=66, fill=ink))
        parts.append(hd.marker_underline(960.0, 128.0, min(520.0, max(220.0, len(lbl) * 34.0)), color=hd.ACCENT_AMBER, seed=f"{seed}_cv_ul"))
    return "\n".join(parts)


def _build_giant_metaphor_overlay(prop_type: str, label: str, text: str, dark_bg: bool, seed: str) -> str:
    """Massive looming hand-drawn shadow/object dwarfing a small stickman."""
    ink = "#F4F6FA" if dark_bg else hd.INK
    p = f"{prop_type} {text}".lower()
    parts: list[str] = []

    if any(k in p for k in ("clock", "time", "5:00", "2am", "hour", "year", "deadline")):
        parts.append(hd.draw_icon_svg("clock", 1320.0, 480.0, size=640.0, dark_bg=dark_bg, seed=f"{seed}_gclk"))
    elif any(k in p for k in ("lock", "wall", "freeze", "stuck", "shut")):
        parts.append(hd.draw_icon_svg("lock", 1320.0, 500.0, size=600.0, dark_bg=dark_bg, seed=f"{seed}_glk"))
    elif any(k in p for k in ("bucket", "overflow", "stress", "99%", "full", "pressure", "tear")):
        parts.append(hd.draw_icon_svg("bucket", 1320.0, 500.0, size=620.0, dark_bg=dark_bg, seed=f"{seed}_gbkt"))
    else:
        # Looming dark stress shadow monster with glowing eyes
        shadow_pts = [
            (960, 920), (920, 580), (990, 320), (1160, 160), (1380, 130),
            (1580, 230), (1680, 470), (1660, 920),
        ]
        parts.append(hd.wobbly_polygon(shadow_pts, fill="#111521" if not dark_bg else "#080D1A", stroke=ink, width=7.0, wobble=8.0, seed=f"{seed}_mon"))
        parts.append(hd.wobbly_circle(1220, 360, 28, fill=hd.ACCENT_RED, stroke="none", width=0.0, seed=f"{seed}_me1"))
        parts.append(hd.wobbly_circle(1390, 360, 28, fill=hd.ACCENT_RED, stroke="none", width=0.0, seed=f"{seed}_me2"))
        parts.append(hd.wobbly_polygon([(1210, 455), (1260, 430), (1310, 458), (1360, 430), (1410, 455)], fill="none", stroke="#FFFFFF", width=7.0, closed=False, seed=f"{seed}_mm"))

    if label.strip():
        lbl = _clean_callout_words(label, text, max_words=3)
        parts.append(hd.marker_text(620.0, 220.0, lbl, size=82, fill=hd.ACCENT_RED if not dark_bg else hd.ACCENT_AMBER, rotate=-2.0))
        parts.append(hd.marker_underline(620.0, 242.0, min(520.0, max(220.0, len(lbl) * 42.0)), color=hd.ACCENT_AMBER, seed=f"{seed}_gm_ul"))
    return "\n".join(parts)


def build_layout_overlay_svg(beat: dict[str, Any], layout: str, stage_name: str) -> str:
    """Build full-frame 1920x1080 transparent hand-drawn SVG layer for the chosen layout."""
    pal = STAGE_PALETTES.get(stage_name, STAGE_PALETTES["stage_white_grey"])
    dark_bg = pal["dark"] == "1"
    prop_type = str(beat.get("prop_type") or "spark")
    label = str(beat.get("label") or "")
    text = str(beat.get("text") or "")
    seed = f"{layout}_{prop_type}_{label}"

    if layout == "full_scene_action":
        inner = _build_full_scene_env(prop_type, label, dark_bg=dark_bg, seed=seed)
    elif layout == "closeup_reaction":
        parts = [hd.draw_icon_svg(prop_type or text, 1480.0, 320.0, size=240.0, dark_bg=dark_bg, seed=f"{seed}_cu")]
        if label.strip():
            lbl = _clean_callout_words(label, text, max_words=3)
            ink = "#F4F6FA" if dark_bg else hd.INK
            parts.append(hd.marker_text(1480.0, 520.0, lbl, size=70, fill=ink, rotate=-1.5))
            parts.append(hd.marker_underline(1480.0, 540.0, min(460.0, max(200.0, len(lbl) * 36.0)), color=hd.ACCENT_RED, seed=f"{seed}_cu_ul"))
        inner = "\n".join(parts)
    elif layout == "big_stat":
        inner = _build_big_stat_overlay(prop_type, label, text, dark_bg=dark_bg, seed=seed)
    elif layout == "simple_chart":
        inner = _build_simple_chart_overlay(prop_type, label, text, dark_bg=dark_bg, seed=seed)
    elif layout == "contrast_verdict":
        inner = _build_contrast_verdict_overlay(label, text, dark_bg=dark_bg, seed=seed)
    else:
        inner = _build_giant_metaphor_overlay(prop_type, label, text, dark_bg=dark_bg, seed=seed)

    return f'<svg xmlns="http://www.w3.org/2000/svg" width="1920" height="1080" viewBox="0 0 1920 1080">\n{inner}\n</svg>'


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
    """Build exact 30 Hz RMS amplitude envelopes for every beat from narration/sentence clips."""
    audio_dir = project_dir / "audio"
    sent_cache: dict[int, tuple[np.ndarray, float]] = {}
    narration_pcm: np.ndarray | None = None
    sample_rate = 12000

    narr_path = project_dir / "narration.wav"
    if not narr_path.exists():
        narr_path = project_dir / "master_audio.wav"
    if narr_path.exists():
        narration_pcm = decode_audio_pcm(narr_path, sample_rate=sample_rate)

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

        # Prefer master narration timeline when available so pause padding stays synced.
        if narration_pcm is not None:
            env = extract_rms_envelope(narration_pcm, sample_rate, start_sec, dur_sec, n_frames)
        else:
            sid = int(b.get("sentence_id") or 0)
            wav_path = audio_dir / f"sent_{sid:04d}.wav" if sid > 0 else None
            mp3_path = audio_dir / f"sent_{sid:04d}.mp3" if sid > 0 else None
            clip_path = wav_path if (wav_path and wav_path.exists()) else (mp3_path if (mp3_path and mp3_path.exists()) else None)
            if clip_path is not None:
                if sid not in sent_cache:
                    pcm = decode_audio_pcm(clip_path, sample_rate=sample_rate)
                    sent_cache[sid] = (pcm, len(pcm) / float(sample_rate))
                pcm, _ = sent_cache[sid]
                rel_start = beat_rel_offset.get(bid, 0.0)
                env = extract_rms_envelope(pcm, sample_rate, rel_start, dur_sec, n_frames)
            else:
                env = [0.0] * n_frames
        envelopes.append(env)

    return envelopes


def _action_pose_params(action: str, t: float, amp: float) -> dict[str, float]:
    """Compute parametric stickman joint angles & facial state for an action at time t & audio amp."""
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
        p["pupil_dx"] = 2.5 * math.sin(t * 1.4)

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
        p["pupil_dx"] = 3.2

    elif action == "thinking_scratch":
        p["torso_lean"] = -2.0
        p["head_tilt"] = -6.0 + 2.0 * math.sin(t * 1.8) + nod * 0.5
        p["sh_l"] = -34.0
        p["el_l"] = 32.0
        p["sh_r"] = 66.0
        p["el_r"] = 104.0 + 8.0 * math.sin(t * 4.5)
        p["brow_y"] = -4.0
        p["brow_ang"] = -10.0
        p["pupil_dx"] = 3.4
        p["pupil_dy"] = -3.6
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
        p["pupil_dy"] = 2.5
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
        p["pupil_dx"] = 2.0 * math.sin(t * 12.0)
        p["smile"] = -0.6

    elif action == "pointing_chart":
        pulse = 8.0 * gest
        p["torso_lean"] = 3.0
        p["head_tilt"] = 2.0 * math.sin(t * 2.8) + nod
        p["sh_l"] = -30.0 - 10.0 * gest
        p["el_l"] = -28.0 - 15.0 * gest
        p["sh_r"] = 88.0 + pulse * 0.6
        p["el_r"] = 6.0 + pulse * 0.4
        p["body_dy"] = bounce
        p["smile"] = 0.45
        p["pupil_dx"] = 4.0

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


def _jitter_offset(boil_step: int, tag: int) -> float:
    """Deterministic fast hash jitter in [-1.0, 1.0] for hand-drawn line boil."""
    h = ((boil_step * 73856093) ^ (tag * 19349663)) & 0xFFFF
    return (h / 32767.5) - 1.0


def _cairo_wobbly_line(
    ctx: cairo.Context,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    boil_step: int,
    tag: int,
    wobble: float = 1.7,
) -> None:
    dx, dy = x2 - x1, y2 - y1
    dist = math.hypot(dx, dy)
    if dist < 4.0:
        ctx.move_to(x1, y1)
        ctx.line_to(x2, y2)
        return
    nx, ny = -dy / dist, dx / dist
    o1 = _jitter_offset(boil_step, tag) * wobble
    o2 = _jitter_offset(boil_step, tag + 7) * wobble
    p1x = x1 + dx * 0.35 + nx * o1
    p1y = y1 + dy * 0.35 + ny * o1
    p2x = x1 + dx * 0.70 + nx * o2
    p2y = y1 + dy * 0.70 + ny * o2
    ctx.move_to(x1, y1)
    ctx.curve_to(p1x, p1y, p2x, p2y, x2, y2)


def _cairo_wobbly_circle_path(
    ctx: cairo.Context,
    cx: float,
    cy: float,
    r: float,
    boil_step: int,
    tag: int,
    wobble: float = 1.5,
    segments: int = 18,
) -> None:
    pts: list[tuple[float, float]] = []
    for i in range(segments):
        ang = (2.0 * math.pi * i) / float(segments)
        rr = r + _jitter_offset(boil_step, tag + i * 3) * wobble
        pts.append((cx + rr * math.cos(ang), cy + rr * math.sin(ang)))
    mids = [
        ((pts[i][0] + pts[(i + 1) % segments][0]) * 0.5, (pts[i][1] + pts[(i + 1) % segments][1]) * 0.5)
        for i in range(segments)
    ]
    ctx.move_to(mids[-1][0], mids[-1][1])
    for i, ctrl in enumerate(pts):
        nx, ny = mids[i]
        ctx.curve_to(
            (mids[(i - 1) % segments][0] + 2.0 * ctrl[0]) / 3.0,
            (mids[(i - 1) % segments][1] + 2.0 * ctrl[1]) / 3.0,
            (nx + 2.0 * ctrl[0]) / 3.0,
            (ny + 2.0 * ctrl[1]) / 3.0,
            nx,
            ny,
        )
    ctx.close_path()


def draw_stickman_rig(
    ctx: cairo.Context,
    cx: float,
    ground_y: float,
    scale: float,
    facing_left: bool,
    params: dict[str, float],
    global_t: float,
    persona: str = "narrator",
    ink_rgb: tuple[float, float, float] = (0.086, 0.094, 0.114),
    show_sweat: bool = False,
) -> None:
    """Draw the hand-drawn stickman rig in cairocffi with subtle line boil, dynamic pupils & persona traits."""
    boil_step = int(global_t * 6.0)

    ctx.save()
    ctx.translate(cx + params["body_dx"], ground_y + params["body_dy"])
    ctx.scale(-scale if facing_left else scale, scale)

    ctx.set_line_width(4.8)
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    ctx.set_line_join(cairo.LINE_JOIN_ROUND)

    hip_x, hip_y = 0.0, -155.0
    leg_len = 155.0
    ctx.set_source_rgb(*ink_rgb)
    for idx, hip_deg in enumerate((params["hip_l"], params["hip_r"])):
        rad = math.radians(hip_deg)
        fx = hip_x + leg_len * math.sin(rad)
        fy = hip_y + leg_len * math.cos(rad)
        _cairo_wobbly_line(ctx, hip_x, hip_y, fx, fy, boil_step, 10 + idx * 17, wobble=1.7)
        ctx.stroke()

    t_rad = math.radians(params["torso_lean"])
    neck_x = hip_x + 167.0 * math.sin(t_rad)
    neck_y = hip_y - 167.0 * math.cos(t_rad)
    sh_x = hip_x + 130.0 * math.sin(t_rad)
    sh_y = hip_y - 130.0 * math.cos(t_rad)

    _cairo_wobbly_line(ctx, hip_x, hip_y, neck_x, neck_y, boil_step, 41, wobble=1.8)
    ctx.stroke()

    for idx, (sh_deg, el_deg) in enumerate(((params["sh_l"], params["el_l"]), (params["sh_r"], params["el_r"]))):
        r1 = math.radians(sh_deg + params["torso_lean"])
        ex = sh_x + 58.0 * math.sin(r1)
        ey = sh_y + 58.0 * math.cos(r1)
        r2 = r1 + math.radians(el_deg)
        hx = ex + 54.0 * math.sin(r2)
        hy = ey + 54.0 * math.cos(r2)
        _cairo_wobbly_line(ctx, sh_x, sh_y, ex, ey, boil_step, 70 + idx * 19, wobble=1.4)
        ctx.stroke()
        _cairo_wobbly_line(ctx, ex, ey, hx, hy, boil_step, 110 + idx * 19, wobble=1.4)
        ctx.stroke()

    ctx.save()
    ctx.translate(neck_x, neck_y)
    ctx.rotate(math.radians(params["head_tilt"]))
    hcx, hcy = 0.0, -58.0

    face_ink_rgb = (0.086, 0.094, 0.114)
    _cairo_wobbly_circle_path(ctx, hcx, hcy, 58.0, boil_step, 150, wobble=1.6, segments=20)
    ctx.set_source_rgb(1.0, 1.0, 1.0)
    ctx.fill_preserve()
    ctx.set_source_rgb(*face_ink_rgb)
    ctx.stroke()

    # Persona hair or glasses
    p_low = persona.lower()
    if p_low in {"researcher", "expert", "study", "quote_male"}:
        ctx.set_line_width(3.0)
        _cairo_wobbly_circle_path(ctx, -18.0, hcy - 7.0, 14.0, boil_step, 210, wobble=0.6, segments=12)
        ctx.stroke()
        _cairo_wobbly_circle_path(ctx, 18.0, hcy - 7.0, 14.0, boil_step, 230, wobble=0.6, segments=12)
        ctx.stroke()
        _cairo_wobbly_line(ctx, -4.0, hcy - 7.0, 4.0, hcy - 7.0, boil_step, 240, wobble=0.4)
        ctx.stroke()
        ctx.set_line_width(4.8)
    elif p_low in {"character", "dialogue", "quote", "female"}:
        ctx.set_line_width(3.6)
        _cairo_wobbly_line(ctx, -16.0, hcy - 54.0, -4.0, hcy - 74.0, boil_step, 250, wobble=0.8)
        ctx.stroke()
        _cairo_wobbly_line(ctx, -4.0, hcy - 74.0, 9.0, hcy - 56.0, boil_step, 260, wobble=0.8)
        ctx.stroke()
        _cairo_wobbly_line(ctx, 9.0, hcy - 56.0, 22.0, hcy - 70.0, boil_step, 270, wobble=0.8)
        ctx.stroke()
        ctx.set_line_width(4.8)

    blink_phase = global_t % 3.1
    if blink_phase < 0.14:
        eye_open = max(0.06, 1.0 - math.sin(math.pi * (blink_phase / 0.14)))
    else:
        eye_open = 1.0
    if params["torso_lean"] > 8.5:
        eye_open *= 0.45

    ctx.set_source_rgb(*face_ink_rgb)
    by = hcy - 24.0 + params["brow_y"]
    ba = math.radians(params["brow_ang"])
    for idx, side in enumerate((-1.0, 1.0)):
        bx = side * 18.0
        dx = 10.5 * math.cos(ba)
        dy = side * 10.5 * math.sin(ba)
        _cairo_wobbly_line(ctx, bx - dx, by - dy, bx + dx, by + dy, boil_step, 290 + idx * 11, wobble=0.7)
        ctx.stroke()

    ey = hcy - 7.0
    for side in (-1.0, 1.0):
        ex = side * 18.0
        if params["wide_eyes"] > 0.5:
            ctx.save()
            ctx.translate(ex, ey)
            ctx.scale(1.0, eye_open)
            _cairo_wobbly_circle_path(ctx, 0.0, 0.0, 10.5, boil_step, 310 + int(side), wobble=0.5, segments=12)
            ctx.set_source_rgb(1.0, 1.0, 1.0)
            ctx.fill_preserve()
            ctx.set_source_rgb(*face_ink_rgb)
            ctx.stroke()
            ctx.arc(params["pupil_dx"] * 0.65, params["pupil_dy"] * 0.65, 3.8, 0.0, 2.0 * math.pi)
            ctx.fill()
            ctx.restore()
        elif eye_open < 0.25:
            _cairo_wobbly_line(ctx, ex - 7.0, ey, ex + 7.0, ey, boil_step, 330 + int(side), wobble=0.6)
            ctx.stroke()
        else:
            ctx.save()
            ctx.translate(ex + params["pupil_dx"], ey + params["pupil_dy"])
            ctx.scale(1.0, eye_open)
            ctx.arc(0.0, 0.0, 5.4, 0.0, 2.0 * math.pi)
            ctx.fill()
            ctx.restore()

    if show_sweat:
        ctx.save()
        ctx.set_source_rgb(0.298, 0.788, 0.941)
        ctx.move_to(44.0, hcy - 28.0)
        ctx.curve_to(38.0, hcy - 14.0, 40.0, hcy - 6.0, 44.0, hcy - 6.0)
        ctx.curve_to(48.0, hcy - 6.0, 50.0, hcy - 14.0, 44.0, hcy - 28.0)
        ctx.fill()
        ctx.restore()
        ctx.set_source_rgb(*face_ink_rgb)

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
        ctx.set_source_rgb(*face_ink_rgb)
        ctx.stroke()
    else:
        curve = params["smile"] * 10.0
        ctx.move_to(-15.0, my)
        ctx.curve_to(-6.0, my + curve, 6.0, my + curve, 15.0, my)
        ctx.stroke()

    ctx.restore()
    ctx.restore()


def _load_frame_map(project_dir: Path) -> dict[int, str]:
    """Optional beat_id -> filename mapping from scenes_prompts.json for grouped scenes."""
    prompts_path = project_dir / "scenes_prompts.json"
    if not prompts_path.exists():
        return {}
    try:
        raw = json.loads(prompts_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    items = raw.get("scenes") if isinstance(raw, dict) else (raw if isinstance(raw, list) else [])
    mapping: dict[int, str] = {}
    if isinstance(items, list):
        for item in items:
            if not isinstance(item, dict):
                continue
            fname = str(item.get("filename") or "").strip()
            if not fname:
                continue
            if isinstance(item.get("beat_ids"), list):
                for bid in item["beat_ids"]:
                    try:
                        mapping[int(bid)] = fname
                    except (TypeError, ValueError):
                        continue
            elif item.get("beat_id") is not None:
                try:
                    mapping[int(item["beat_id"])] = fname
                except (TypeError, ValueError):
                    continue
    return mapping


def resolve_hybrid_beat_asset(
    project_dir: Path,
    beat_id: int,
    frame_map: dict[int, str] | None = None,
) -> tuple[str, Path | None]:
    """Resolve hybrid beat source by priority: hook clip > illustrated frame > SVG fallback."""
    hooks_dir = project_dir / "hooks"
    for name in (f"hook_{beat_id:02d}.mp4", f"hook_{beat_id:03d}.mp4", f"hook_{beat_id:04d}.mp4"):
        cand = hooks_dir / name
        if cand.is_file() and cand.stat().st_size > 0:
            return "hook_video", cand

    frames_dir = project_dir / "frames"
    frame_candidates = [f"scene_{beat_id:02d}.png", f"scene_{beat_id:03d}.png", f"scene_{beat_id:04d}.png"]
    if frame_map and beat_id in frame_map:
        mapped = frame_map[beat_id]
        if mapped not in frame_candidates:
            frame_candidates.insert(0, mapped)
    for name in frame_candidates:
        cand = frames_dir / name
        if cand.is_file() and cand.stat().st_size > 0:
            return "frame_image", cand

    return "svg_fallback", None


def _load_image_surface(path_str: str) -> cairo.ImageSurface:
    """Load an image file into an owned Cairo ARGB32 surface via Pillow."""
    with Image.open(path_str) as img:
        rgba = img.convert("RGBA")
        w, h = rgba.size
        arr = np.asarray(rgba, dtype=np.uint8)
        bgra = np.empty_like(arr)
        alpha = arr[:, :, 3].astype(np.float32) / 255.0
        bgra[:, :, 0] = (arr[:, :, 2].astype(np.float32) * alpha).astype(np.uint8)
        bgra[:, :, 1] = (arr[:, :, 1].astype(np.float32) * alpha).astype(np.uint8)
        bgra[:, :, 2] = (arr[:, :, 0].astype(np.float32) * alpha).astype(np.uint8)
        bgra[:, :, 3] = arr[:, :, 3]
        surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, w, h)
        stride = surf.get_stride()
        raw_bytes = bgra.tobytes()
        data = surf.get_data()
        row_bytes = w * 4
        if stride == row_bytes:
            data[:] = raw_bytes
        else:
            for row in range(h):
                src_off = row * row_bytes
                dst_off = row * stride
                data[dst_off : dst_off + row_bytes] = raw_bytes[src_off : src_off + row_bytes]
        surf.mark_dirty()
        return surf


def _read_exact_bytes(stream: Any, size: int) -> bytes:
    """Read exactly size bytes from a stream unless EOF is reached."""
    buf = bytearray()
    while len(buf) < size:
        chunk = stream.read(size - len(buf))
        if not chunk:
            break
        buf.extend(chunk)
    return bytes(buf)


def _stream_hook_video_frames(video_path: str, n_frames: int, out_pipe: Any) -> int:
    """Decode hook_XX.mp4 scaled/cropped to 1920x1080 bgr0 at FPS, trimmed or padded to n_frames."""
    frame_bytes = 1920 * 1080 * 4
    cmd = [
        "ffmpeg", "-v", "error", "-i", video_path,
        "-vf", f"scale=1920:1080:force_original_aspect_ratio=increase:flags=lanczos,crop=1920:1080,unsharp=5:5:0.7:3:3:0.0,fps={FPS}",
        "-f", "rawvideo", "-pix_fmt", "bgr0", "-",
    ]
    dec = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert dec.stdout is not None
    written = 0
    last_frame: bytes | None = None
    try:
        while written < n_frames:
            chunk = _read_exact_bytes(dec.stdout, frame_bytes)
            if len(chunk) == frame_bytes:
                last_frame = chunk
                out_pipe.write(chunk)
                written += 1
            else:
                if last_frame is None:
                    raise RuntimeError(f"Hook clip produced no decodable frames: {video_path}")
                while written < n_frames:
                    out_pipe.write(last_frame)
                    written += 1
                break
    finally:
        dec.stdout.close()
        if dec.poll() is None:
            dec.terminate()
        stderr_data = dec.stderr.read() if dec.stderr else b""
        if dec.stderr:
            dec.stderr.close()
        dec.wait()
        if last_frame is None and stderr_data:
            raise RuntimeError(
                f"Hook clip decode failed ({video_path}): {stderr_data.decode('utf-8', 'ignore')[-400:]}"
            )
    return written


KEN_BURNS_MODES = ("zoom_in", "pan_right", "zoom_out", "pan_left")


def get_ken_burns_motion(motion_index: int) -> dict[str, Any]:
    """Return an edge-safe subtle Ken Burns motion preset cycling 4 distinct directions."""
    mode = KEN_BURNS_MODES[motion_index % len(KEN_BURNS_MODES)]
    if mode == "zoom_in":
        return {"mode": mode, "z0": 1.02, "z1": 1.08, "dx0": 0.0, "dx1": 0.0, "dy0": 6.0, "dy1": -6.0}
    if mode == "pan_right":
        return {"mode": mode, "z0": 1.06, "z1": 1.06, "dx0": -28.0, "dx1": 28.0, "dy0": 0.0, "dy1": 0.0}
    if mode == "zoom_out":
        return {"mode": mode, "z0": 1.08, "z1": 1.02, "dx0": 0.0, "dx1": 0.0, "dy0": -6.0, "dy1": 6.0}
    return {"mode": mode, "z0": 1.06, "z1": 1.06, "dx0": 28.0, "dx1": -28.0, "dy0": 0.0, "dy1": 0.0}


def _draw_bold_outlined_callout(
    ctx: cairo.Context,
    label_text: str,
    dark_bg: bool,
    t: float,
) -> None:
    """Draw bold outlined callout text over illustrated frames (top-left safe zone)."""
    callout = label_text.strip().upper()
    if not callout:
        return
    words = callout.split()[:4]
    lines = _wrap_callout_lines(" ".join(words), max_chars=16)
    alpha = lerp(0.0, 1.0, cosine_ease(t / 0.25))

    ctx.save()
    ctx.select_font_face("DejaVu Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
    font_size = 76.0 if max(len(ln) for ln in lines) <= 12 else 62.0
    ctx.set_font_size(font_size)
    max_width = 860.0  # Stay inside top-left zone, well clear of bottom-right YouTube badge.
    widest = max(ctx.text_extents(ln)[2] for ln in lines)
    if widest > max_width and widest > 0:
        font_size *= max_width / widest
        ctx.set_font_size(font_size)
    ctx.set_line_join(cairo.LINE_JOIN_ROUND)
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)

    fill_rgba = (1.0, 0.89, 0.36, alpha) if dark_bg else (1.0, 1.0, 1.0, alpha)
    stroke_rgba = (0.08, 0.10, 0.14, alpha)
    shadow_rgba = (0.0, 0.0, 0.0, 0.35 * alpha)

    x_pos = 96.0
    y_base = 128.0
    line_step = font_size * 1.18

    for idx, line in enumerate(lines):
        y_pos = y_base + idx * line_step
        ctx.new_path()
        ctx.move_to(x_pos + 5.0, y_pos + 6.0)
        ctx.text_path(line)
        ctx.set_source_rgba(*shadow_rgba)
        ctx.fill()

        ctx.new_path()
        ctx.move_to(x_pos, y_pos)
        ctx.text_path(line)
        ctx.set_source_rgba(*stroke_rgba)
        ctx.set_line_width(14.0)
        ctx.stroke_preserve()
        ctx.set_source_rgba(*fill_rgba)
        ctx.fill()

    ctx.restore()


def _render_ken_burns_frame(
    ctx: cairo.Context,
    img_surf: cairo.ImageSurface,
    beat_id: int,
    f_i: int,
    n_frames: int,
    label_text: str,
    dark_bg: bool,
    motion_index: int | None = None,
) -> None:
    """Paint an illustrated PNG with alternating subtle Ken Burns motion and bold callout text."""
    progress = f_i / float(max(1, n_frames - 1))
    eased = cosine_ease(progress)
    preset = get_ken_burns_motion(beat_id if motion_index is None else motion_index)
    kb_zoom = lerp(preset["z0"], preset["z1"], eased)
    pan_dx = lerp(preset["dx0"], preset["dx1"], eased)
    pan_dy = lerp(preset["dy0"], preset["dy1"], eased)

    img_w = float(max(1, img_surf.get_width()))
    img_h = float(max(1, img_surf.get_height()))
    cover_scale = max(1920.0 / img_w, 1080.0 / img_h) * kb_zoom

    ctx.save()
    ctx.set_operator(cairo.OPERATOR_SOURCE)
    ctx.set_source_rgb(0.082, 0.133, 0.220) if dark_bg else ctx.set_source_rgb(0.980, 0.965, 0.933)
    ctx.paint()
    ctx.set_operator(cairo.OPERATOR_OVER)

    ctx.translate(960.0 + pan_dx, 540.0 + pan_dy)
    ctx.scale(cover_scale, cover_scale)
    ctx.translate(-img_w * 0.5, -img_h * 0.5)
    ctx.set_source_surface(img_surf, 0.0, 0.0)
    ctx.paint()
    ctx.restore()
    # Top-left keyword/tag overlay intentionally disabled so only the clean illustration
    # and bottom-center faster-whisper word-level captions appear on screen.
    _ = (label_text, dark_bg)


def _paint_static_cover(ctx: cairo.Context, img_surf: cairo.ImageSurface, dark_bg: bool) -> None:
    """Paint an illustrated PNG as a *static* cover frame: no pan, no zoom.

    The camera stays still; all motion comes from the animated stickman rig
    drawn on top (see _render_segment_worker Priority 2).
    """
    img_w = float(max(1, img_surf.get_width()))
    img_h = float(max(1, img_surf.get_height()))
    cover_scale = max(1920.0 / img_w, 1080.0 / img_h)
    ctx.save()
    ctx.set_operator(cairo.OPERATOR_SOURCE)
    ctx.set_source_rgb(0.082, 0.133, 0.220) if dark_bg else ctx.set_source_rgb(0.980, 0.965, 0.933)
    ctx.paint()
    ctx.set_operator(cairo.OPERATOR_OVER)
    ctx.translate(960.0, 540.0)
    ctx.scale(cover_scale, cover_scale)
    ctx.translate(-img_w * 0.5, -img_h * 0.5)
    ctx.set_source_surface(img_surf, 0.0, 0.0)
    ctx.paint()
    ctx.restore()


def prepare_assets_and_envelopes(project_dir: Path, beats: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Resolve hybrid beat assets (hooks > frames > SVG fallback) and compute 30 Hz RMS audio sync."""
    t0 = time.time()
    scenes_dir = project_dir / "scenes"
    cache_dir = project_dir / "cache"
    scenes_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    envelopes = compute_beat_envelopes(project_dir, beats)
    frame_map = _load_frame_map(project_dir)

    # Film crew: carry full-body acting from scenes_prompts.json onto beats
    # (render_video consumes beats.json, action_director enriches scenes), and
    # choreograph any beat still missing acting so no beat renders static.
    acting_by_beat: dict[int, dict[str, Any]] = {}
    prompts_path = project_dir / "scenes_prompts.json"
    if prompts_path.exists():
        try:
            raw_prompts = json.loads(prompts_path.read_text(encoding="utf-8"))
            for sc in raw_prompts.get("scenes", []) if isinstance(raw_prompts, dict) else []:
                if isinstance(sc, dict) and isinstance(sc.get("acting"), dict):
                    bid = sc.get("beat_id") or sc.get("scene_id")
                    if bid is not None:
                        acting_by_beat[int(bid)] = sc["acting"]
        except Exception:
            pass
    for b in beats:
        if not isinstance(b.get("acting"), dict) and int(b.get("beat_id") or 0) in acting_by_beat:
            b["acting"] = acting_by_beat[int(b["beat_id"])]
    if any(not isinstance(b.get("acting"), dict) for b in beats):
        try:
            import action_director as _ad

            _ad.enrich_scenes_with_acting(beats)
        except Exception as exc:  # never fatal: legacy pose inference still applies
            print(f"Warning: acting enrichment skipped ({exc})", flush=True)

    enriched: list[dict[str, Any]] = []
    prev_beat: dict[str, Any] | None = None
    prev_layout: str | None = None
    unique_stages = set()
    unique_overlays = set()
    mode_counts = {"hook_video": 0, "frame_image": 0, "svg_fallback": 0}
    kb_motion_cursor = 0

    for b, env in zip(beats, envelopes):
        bid = int(b["beat_id"])
        action = normalize_action_tag(b)
        layout = infer_scene_layout(b, prev_layout)
        entrance = infer_entrance(b, prev_beat, layout)
        stage = str(b.get("stage") or "stage_white_grey")
        media_mode, media_path = resolve_hybrid_beat_asset(project_dir, bid, frame_map=frame_map)
        mode_counts[media_mode] += 1

        item: dict[str, Any] = {
            **b,
            "action": action,
            "layout": layout,
            "prev_action": prev_beat["action"] if prev_beat else action,
            "entrance": entrance,
            "media_mode": media_mode,
            "rms_env": env,
        }
        if media_path is not None:
            item["media_path"] = str(media_path)
        if media_mode == "frame_image":
            item["kb_motion_index"] = kb_motion_cursor
            item["kb_motion"] = get_ken_burns_motion(kb_motion_cursor)["mode"]
            kb_motion_cursor += 1

        if media_mode == "svg_fallback":
            stage_svg_txt = build_stage_svg(stage, layout)
            stage_png = rasterize_cached(stage_svg_txt, cache_dir, f"stage_{stage}_{layout}", 1920, 1080)
            unique_stages.add(stage_png.name)

            beat_bg_png = scenes_dir / f"beat_{bid:04d}_bg.png"
            if not beat_bg_png.exists():
                try:
                    os.link(stage_png, beat_bg_png)
                except (OSError, AttributeError, NotImplementedError):
                    shutil.copyfile(stage_png, beat_bg_png)

            overlay_svg_txt = build_layout_overlay_svg(b, layout, stage)
            overlay_png = rasterize_cached(overlay_svg_txt, cache_dir, f"lay_{layout}", 1920, 1080)
            unique_overlays.add(overlay_png.name)
            item["bg_png"] = str(beat_bg_png)
            item["stage_png"] = str(stage_png)
            item["overlay_png"] = str(overlay_png)

        enriched.append(item)
        prev_beat = item
        prev_layout = layout

    elapsed = time.time() - t0
    print(
        f"Prepared {len(enriched)} 30fps beats in {elapsed:.2f}s "
        f"(hooks={mode_counts['hook_video']}, frames={mode_counts['frame_image']}, "
        f"svg_fallback={mode_counts['svg_fallback']}; "
        f"cache: {len(unique_stages)} stages, {len(unique_overlays)} layout scenes)",
        flush=True,
    )
    return enriched


def _layout_character_placement(layout: str, framing: str) -> tuple[float, float, float, bool]:
    """Return (char_cx, ground_y, scale, facing_left) for each of the 6 layouts."""
    if layout == "closeup_reaction":
        return 640.0, 1320.0, 2.45, False
    if layout == "giant_metaphor":
        return 420.0, 920.0, 0.65, False
    if layout == "big_stat":
        return 350.0, 945.0, 0.90, False
    if layout == "contrast_verdict":
        return 960.0, 975.0, 0.72, False
    if layout == "simple_chart":
        return 370.0, 920.0, 0.96, False
    # full_scene_action
    if framing == "right":
        return 430.0, 920.0, 1.0, False
    return 440.0, 920.0, 1.02, False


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
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
        str(tmp_seg),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    total_frames = 0
    try:
        for b in grp:
            media_mode = str(b.get("media_mode") or "svg_fallback")
            media_path = b.get("media_path")
            stage = str(b.get("stage") or "stage_white_grey")
            dark_bg = STAGE_PALETTES.get(stage, {}).get("dark") == "1"
            env: list[float] = b["rms_env"]
            n_frames = len(env)

            # Priority 1: Animated Wan 2.2 / Colab hook clip trimmed/padded to beat duration.
            if media_mode == "hook_video" and media_path and Path(media_path).exists():
                total_frames += _stream_hook_video_frames(str(media_path), n_frames, proc.stdin)
                continue

            # Priority 2: Illustrated PNG as a STATIC frame, stickman rig animated on top.
            # (Was Ken-Burns pan/zoom over a frozen image: the character never acted.)
            if media_mode == "frame_image" and media_path and Path(media_path).exists():
                img_surf = surf_cache.get(str(media_path))
                if img_surf is None:
                    img_surf = _load_image_surface(str(media_path))
                    surf_cache[str(media_path)] = img_surf
                f_layout = str(b.get("layout") or "full_scene_action")
                f_framing = str(b.get("framing") or "left")
                f_ink = (0.957, 0.965, 0.980) if dark_bg else (0.086, 0.094, 0.114)
                f_persona = str(b.get("speaker") or "narrator")
                f_action = b["action"]
                f_prev = b["prev_action"]
                f_entrance = b["entrance"]
                f_start = float(b["start_sec"])
                f_cx, f_ground, f_scale, f_left = _layout_character_placement(f_layout, f_framing)
                f_sweat = f_action in {"frantic_typing", "shocked_recoil", "slumped_exhausted"}
                for f_i in range(n_frames):
                    t = f_i / float(FPS)
                    amp = env[f_i]
                    _paint_static_cover(ctx, img_surf, dark_bg)
                    cur_p = _action_pose_params(f_action, t, amp)
                    if f_entrance == "none" and f_prev != f_action and t < 0.25:
                        prev_p = _action_pose_params(f_prev, t, 0.0)
                        blend = cosine_ease(t / 0.25)
                        params = {k: lerp(prev_p[k], cur_p[k], blend) for k in cur_p}
                    else:
                        params = cur_p
                    ent_dx = 0.0
                    if f_entrance == "slide_left" and t < 0.36:
                        ent_dx = -300.0 * (1.0 - cosine_ease(t / 0.36))
                    elif f_entrance == "slide_right" and t < 0.36:
                        ent_dx = 300.0 * (1.0 - cosine_ease(t / 0.36))
                    draw_stickman_rig(
                        ctx=ctx, cx=f_cx + ent_dx, ground_y=f_ground, scale=f_scale,
                        facing_left=f_left, params=params, global_t=f_start + t,
                        persona=f_persona, ink_rgb=f_ink, show_sweat=f_sweat,
                    )
                    frame_surf.flush()
                    proc.stdin.write(frame_surf.get_data())
                    total_frames += 1
                continue

            # Priority 3: Existing hand_drawn.py SVG + cairocffi stickman rig fallback.
            bg_surf = get_surface(b["stage_png"])
            overlay_surf = get_surface(b["overlay_png"])

            layout = str(b.get("layout") or "full_scene_action")
            framing = str(b.get("framing") or "left")
            ink_rgb = (0.957, 0.965, 0.980) if dark_bg else (0.086, 0.094, 0.114)
            persona = str(b.get("speaker") or "narrator")
            action = b["action"]
            prev_action = b["prev_action"]
            entrance = b["entrance"]
            beat_global_start = float(b["start_sec"])

            char_cx, ground_y, scale, facing_left = _layout_character_placement(layout, framing)
            show_sweat = action in {"frantic_typing", "shocked_recoil", "slumped_exhausted"}

            for f_i in range(n_frames):
                t = f_i / float(FPS)
                global_t = beat_global_start + t
                amp = env[f_i]

                ctx.set_operator(cairo.OPERATOR_SOURCE)
                ctx.set_source_surface(bg_surf, 0.0, 0.0)
                ctx.paint()
                ctx.set_operator(cairo.OPERATOR_OVER)

                # Smooth gentle cosine reveal on the layout overlay layer
                ov_ease = cosine_ease(t / 0.28)
                ov_scale = lerp(0.95, 1.0, ov_ease)
                ov_dy = (1.0 - ov_ease) * 18.0
                ctx.save()
                ctx.translate(960.0, 540.0 + ov_dy)
                ctx.scale(ov_scale, ov_scale)
                ctx.translate(-960.0, -540.0)
                ctx.set_source_surface(overlay_surf, 0.0, 0.0)
                ctx.paint_with_alpha(lerp(0.25, 1.0, ov_ease))
                ctx.restore()

                cur_p = _action_pose_params(action, t, amp)
                if entrance == "none" and prev_action != action and t < 0.25:
                    prev_p = _action_pose_params(prev_action, t, 0.0)
                    blend = cosine_ease(t / 0.25)
                    params = {k: lerp(prev_p[k], cur_p[k], blend) for k in cur_p}
                else:
                    params = cur_p

                ent_dx = 0.0
                if entrance == "slide_left" and t < 0.36:
                    ent_dx = -300.0 * (1.0 - cosine_ease(t / 0.36))
                elif entrance == "slide_right" and t < 0.36:
                    ent_dx = 300.0 * (1.0 - cosine_ease(t / 0.36))

                draw_stickman_rig(
                    ctx=ctx,
                    cx=char_cx + ent_dx,
                    ground_y=ground_y,
                    scale=scale,
                    facing_left=facing_left,
                    params=params,
                    global_t=global_t,
                    persona=persona,
                    ink_rgb=ink_rgb,
                    show_sweat=show_sweat,
                )

                frame_surf.flush()
                proc.stdin.write(frame_surf.get_data())
                total_frames += 1

        proc.stdin.close()
        stderr_bytes = proc.stderr.read() if proc.stderr else b""
        if proc.stderr:
            proc.stderr.close()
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


def mux_final_video(
    project_dir: Path,
    slug: str,
    seg_paths: list[Path],
    out_dir: Path,
    *,
    burn_captions: bool = True,
    ass_path: Path | None = None,
    whisper_model: str = gc.DEFAULT_WHISPER_MODEL,
    require_captions: bool = False,
) -> Path:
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
    if not master_wav.exists() and (project_dir / "audio" / "master.wav").exists():
        master_wav = project_dir / "audio" / "master.wav"

    active_ass: Path | None = None
    if burn_captions:
        candidate_ass = ass_path or (out_dir / f"{slug}_captions.ass")
        if candidate_ass.exists() and candidate_ass.stat().st_size > 0:
            active_ass = candidate_ass
            print(f"Using existing ASS captions: {active_ass}", flush=True)
        elif master_wav.exists():
            try:
                active_ass = gc.generate_ass_captions(
                    master_wav,
                    candidate_ass,
                    model_name=whisper_model,
                )
            except Exception as exc:
                if require_captions:
                    raise
                print(
                    f"Warning: faster-whisper ASS caption generation skipped ({exc}); muxing without burned-in captions.",
                    file=sys.stderr,
                    flush=True,
                )
        elif require_captions:
            raise FileNotFoundError(f"Master audio missing for required captions: {master_wav}")

    if active_ass is not None and "Dialogue:" in active_ass.read_text(encoding="utf-8", errors="ignore"):
        escaped_ass = gc.escape_ffmpeg_ass_path(active_ass)
        print(f"Burning word-level ASS captions into {final_mp4.name} using -vf ass=...", flush=True)
        cmd = [
            "ffmpeg", "-y", "-threads", "0",
            "-i", str(video_only),
            "-i", str(master_wav),
            "-vf", f"scale=1920:1080:force_original_aspect_ratio=increase:flags=lanczos,crop=1920:1080,unsharp=5:5:0.7:3:3:0.0,ass={escaped_ass}",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", "-shortest",
            str(final_mp4),
        ]
    else:
        cmd = [
            "ffmpeg", "-y", "-threads", "0",
            "-i", str(video_only),
            "-i", str(master_wav),
            "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest",
            str(final_mp4),
        ]

    subprocess.run(cmd, check=True, capture_output=True, text=True)
    print(f"Muxed final video: {final_mp4}", flush=True)
    return final_mp4


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="True 30 fps cairocffi hand-drawn stickman renderer with rotating scene layouts.")
    parser.add_argument("--slug", required=True, help="Project slug inside projects/<slug>/")
    parser.add_argument("--project-dir", type=Path, help="Override project directory path")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--workers", type=int, help="Override multiprocessing worker count (default: os.cpu_count())")
    parser.add_argument("--assets-only", action="store_true", help="Prepare stage/layout PNGs & RMS envelopes without FFmpeg encode")
    parser.add_argument("--force-segments", action="store_true", help="Clear existing segments before rendering")
    parser.add_argument("--no-captions", action="store_true", help="Disable burned-in faster-whisper ASS captions")
    parser.add_argument("--ass-file", type=Path, default=None, help="Use an existing .ass subtitle file instead of running faster-whisper")
    parser.add_argument("--whisper-model", default=gc.DEFAULT_WHISPER_MODEL, help=f"faster-whisper model for word captions (default: {gc.DEFAULT_WHISPER_MODEL})")
    parser.add_argument("--require-captions", action="store_true", help="Abort if word-level ASS caption generation fails")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    project_dir = args.project_dir or (BASE_DIR / "projects" / args.slug)
    beats_path = project_dir / "beats.json"
    beats_data = json.loads(beats_path.read_text(encoding="utf-8"))

    enriched = prepare_assets_and_envelopes(project_dir, beats_data["beats"])
    beats_data["beats"] = [
        {k: v for k, v in b.items() if k not in {"stage_png", "overlay_png", "prop_png", "arrow_png", "rms_env", "media_path"}}
        for b in enriched
    ]
    beats_path.write_text(json.dumps(beats_data, indent=2) + "\n", encoding="utf-8")

    if args.assets_only:
        return

    if args.force_segments:
        shutil.rmtree(project_dir / "segments", ignore_errors=True)

    seg_paths = render_segments(project_dir, enriched, workers=args.workers)
    final_mp4 = mux_final_video(
        project_dir,
        args.slug,
        seg_paths,
        args.output_dir,
        burn_captions=not args.no_captions,
        ass_path=args.ass_file,
        whisper_model=args.whisper_model,
        require_captions=args.require_captions,
    )

    grid_path = args.output_dir / f"{args.slug}_qa_grid.png"
    subprocess.run([
        sys.executable, str(BASE_DIR / "scripts/qa_check.py"), "--video", str(final_mp4), "--out", str(grid_path)
    ], check=True)


if __name__ == "__main__":
    main()
