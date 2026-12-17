#!/usr/bin/env python3
"""Shared hand-drawn comic ink primitives, focal lighting, and expressive stickman SVG helpers."""

from __future__ import annotations

import hashlib
import math
import random
from typing import Iterable

INK = "#16181D"
WARM_PAPER = "#FAF6EE"
WARM_CREAM = "#F3EBD8"
MOODY_NAVY = "#15223E"
MOODY_SLATE = "#1C2333"
GROUND_WARM = "#DFD5C0"
GROUND_DARK = "#0E172C"

ACCENT_RED = "#E53935"
ACCENT_AMBER = "#F4A236"
ACCENT_CYAN = "#4CC9F0"
ACCENT_BLUE = "#5B9BD5"
ACCENT_GREEN = "#43A047"

FONT_DISPLAY = "Patrick Hand, Caveat Brush, Comic Sans MS, DejaVu Sans, sans-serif"


def escape_xml(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def seeded_rng(seed_key: str | int) -> random.Random:
    digest = hashlib.sha256(str(seed_key).encode("utf-8")).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def _subdivide_segment(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    step: float,
    wobble: float,
    rng: random.Random,
) -> list[tuple[float, float]]:
    dx = x2 - x1
    dy = y2 - y1
    dist = math.hypot(dx, dy)
    if dist < 1e-3:
        return [(x1, y1)]
    n = max(2, int(math.ceil(dist / max(8.0, step))))
    nx, ny = -dy / dist, dx / dist
    pts: list[tuple[float, float]] = [(x1, y1)]
    for i in range(1, n):
        t = i / float(n)
        bx = x1 + dx * t
        by = y1 + dy * t
        # Taper jitter near endpoints so corners still meet cleanly.
        env = math.sin(math.pi * t)
        offset = rng.uniform(-wobble, wobble) * (0.45 + 0.55 * env)
        pts.append((bx + nx * offset, by + ny * offset))
    return pts


def wobble_path_d(
    points: Iterable[tuple[float, float]],
    wobble: float = 2.2,
    step: float = 26.0,
    closed: bool = False,
    seed: str | int = "path",
) -> str:
    """Convert polygon/polyline vertices into a smooth hand-drawn quadratic SVG path."""
    pts = list(points)
    if len(pts) < 2:
        return ""
    rng = seeded_rng(seed)
    dense: list[tuple[float, float]] = []
    limit = len(pts) if closed else len(pts) - 1
    for i in range(limit):
        p1 = pts[i]
        p2 = pts[(i + 1) % len(pts)]
        dense.extend(_subdivide_segment(p1[0], p1[1], p2[0], p2[1], step=step, wobble=wobble, rng=rng))
    if not closed:
        dense.append(pts[-1])

    if len(dense) < 3:
        cmds = [f"M {dense[0][0]:.1f} {dense[0][1]:.1f}"]
        for px, py in dense[1:]:
            cmds.append(f"L {px:.1f} {py:.1f}")
        if closed:
            cmds.append("Z")
        return " ".join(cmds)

    if closed:
        mids = [
            ((dense[i][0] + dense[(i + 1) % len(dense)][0]) * 0.5, (dense[i][1] + dense[(i + 1) % len(dense)][1]) * 0.5)
            for i in range(len(dense))
        ]
        cmds = [f"M {mids[-1][0]:.1f} {mids[-1][1]:.1f}"]
        for i, ctrl in enumerate(dense):
            cmds.append(f"Q {ctrl[0]:.1f} {ctrl[1]:.1f} {mids[i][0]:.1f} {mids[i][1]:.1f}")
        cmds.append("Z")
        return " ".join(cmds)

    cmds = [f"M {dense[0][0]:.1f} {dense[0][1]:.1f}"]
    for i in range(1, len(dense) - 1):
        mx = (dense[i][0] + dense[i + 1][0]) * 0.5
        my = (dense[i][1] + dense[i + 1][1]) * 0.5
        cmds.append(f"Q {dense[i][0]:.1f} {dense[i][1]:.1f} {mx:.1f} {my:.1f}")
    cmds.append(f"L {dense[-1][0]:.1f} {dense[-1][1]:.1f}")
    return " ".join(cmds)


def wobbly_line(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    stroke: str = INK,
    width: float = 5.0,
    wobble: float = 2.1,
    seed: str | int = "line",
    dash: str | None = None,
    opacity: float = 1.0,
) -> str:
    d = wobble_path_d([(x1, y1), (x2, y2)], wobble=wobble, step=24.0, closed=False, seed=seed)
    attrs = [
        f'd="{d}"',
        'fill="none"',
        f'stroke="{stroke}"',
        f'stroke-width="{width:.1f}"',
        'stroke-linecap="round"',
        'stroke-linejoin="round"',
    ]
    if dash:
        attrs.append(f'stroke-dasharray="{dash}"')
    if opacity < 1.0:
        attrs.append(f'opacity="{opacity:.2f}"')
    return f"<path {' '.join(attrs)}/>"


def wobbly_polygon(
    points: list[tuple[float, float]],
    fill: str = "none",
    stroke: str = INK,
    width: float = 5.0,
    wobble: float = 2.4,
    closed: bool = True,
    seed: str | int = "poly",
    opacity: float = 1.0,
) -> str:
    d = wobble_path_d(points, wobble=wobble, step=26.0, closed=closed, seed=seed)
    attrs = [
        f'd="{d}"',
        f'fill="{fill}"',
        f'stroke="{stroke}"',
        f'stroke-width="{width:.1f}"',
        'stroke-linecap="round"',
        'stroke-linejoin="round"',
    ]
    if opacity < 1.0:
        attrs.append(f'opacity="{opacity:.2f}"')
    return f"<path {' '.join(attrs)}/>"


def wobbly_rect(
    x: float,
    y: float,
    w: float,
    h: float,
    fill: str = "none",
    stroke: str = INK,
    width: float = 5.0,
    wobble: float = 2.5,
    seed: str | int = "rect",
    opacity: float = 1.0,
) -> str:
    pts = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
    return wobbly_polygon(pts, fill=fill, stroke=stroke, width=width, wobble=wobble, closed=True, seed=seed, opacity=opacity)


def wobbly_circle(
    cx: float,
    cy: float,
    r: float,
    fill: str = "none",
    stroke: str = INK,
    width: float = 5.0,
    wobble: float = 2.2,
    seed: str | int = "circ",
    segments: int = 20,
    opacity: float = 1.0,
) -> str:
    rng = seeded_rng(seed)
    pts: list[tuple[float, float]] = []
    for i in range(segments):
        ang = (2.0 * math.pi * i) / float(segments)
        rr = r + rng.uniform(-wobble, wobble)
        pts.append((cx + rr * math.cos(ang), cy + rr * math.sin(ang)))
    d = wobble_path_d(pts, wobble=wobble * 0.35, step=35.0, closed=True, seed=f"{seed}_c")
    attrs = [
        f'd="{d}"',
        f'fill="{fill}"',
        f'stroke="{stroke}"',
        f'stroke-width="{width:.1f}"',
        'stroke-linecap="round"',
        'stroke-linejoin="round"',
    ]
    if opacity < 1.0:
        attrs.append(f'opacity="{opacity:.2f}"')
    return f"<path {' '.join(attrs)}/>"


def focal_glow_def(glow_id: str, color: str, peak_opacity: float = 0.36) -> str:
    return (
        f'<radialGradient id="{glow_id}" cx="50%" cy="50%" r="50%">'
        f'<stop offset="0%" stop-color="{color}" stop-opacity="{peak_opacity:.2f}"/>'
        f'<stop offset="55%" stop-color="{color}" stop-opacity="{peak_opacity * 0.42:.2f}"/>'
        f'<stop offset="100%" stop-color="{color}" stop-opacity="0"/>'
        "</radialGradient>"
    )


def marker_underline(
    cx: float,
    y: float,
    width: float,
    color: str = ACCENT_AMBER,
    thickness: float = 11.0,
    seed: str | int = "underline",
) -> str:
    x1 = cx - width * 0.5
    x2 = cx + width * 0.5
    s1 = wobbly_line(x1, y, x2, y - 3.0, stroke=color, width=thickness, wobble=3.4, seed=f"{seed}_1", opacity=0.88)
    s2 = wobbly_line(x1 + 14.0, y + 9.0, x2 - 22.0, y + 6.0, stroke=color, width=thickness * 0.55, wobble=2.8, seed=f"{seed}_2", opacity=0.72)
    return f"{s1}\n{s2}"


def marker_text(
    x: float,
    y: float,
    text: str,
    size: int = 76,
    fill: str = INK,
    anchor: str = "middle",
    rotate: float = 0.0,
    stroke: str | None = None,
    stroke_width: float = 0.0,
) -> str:
    esc = escape_xml(text)
    tf = f' transform="rotate({rotate:.1f} {x:.1f} {y:.1f})"' if abs(rotate) > 0.05 else ""
    stroke_attr = f' stroke="{stroke}" stroke-width="{stroke_width:.1f}" paint-order="stroke"' if stroke and stroke_width > 0 else ""
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-family="{FONT_DISPLAY}" '
        f'font-size="{size}" font-weight="900" fill="{fill}" text-anchor="{anchor}"{stroke_attr}{tf}>{esc}</text>'
    )


def draw_stickman_svg(
    cx: float,
    ground_y: float,
    scale: float = 1.0,
    facing_left: bool = False,
    expression: str = "stressed",
    persona: str = "narrator",
    pupil_dx: float = 0.0,
    pupil_dy: float = 0.0,
    seed: str | int = "stickman",
    stroke_color: str = INK,
    head_fill: str = "#FFFFFF",
    seated: bool = False,
    arms_mode: str = "default",
) -> str:
    """Render an expressive hand-drawn stickman SVG group with dynamic pupils, brows, and persona traits."""
    parts: list[str] = []
    sx = -scale if facing_left else scale
    parts.append(f'<g transform="translate({cx:.1f}, {ground_y:.1f}) scale({sx:.3f}, {scale:.3f})">')

    lw = 6.5
    hip_x, hip_y = 0.0, -155.0
    torso_lean = 0.0
    head_tilt = 0.0
    if expression == "slumped":
        torso_lean = 12.0
        head_tilt = 14.0
    elif expression == "shocked":
        torso_lean = -8.0
        head_tilt = -9.0
    elif expression == "thinking":
        torso_lean = -3.0
        head_tilt = -7.0
    elif expression == "stressed":
        torso_lean = 6.0
        head_tilt = 5.0

    if seated:
        # Bent seated knees + lower torso
        parts.append(wobbly_polygon([(hip_x, hip_y), (75.0, hip_y + 15.0), (88.0, -2.0)], fill="none", stroke=stroke_color, width=lw, closed=False, seed=f"{seed}_leg1"))
        parts.append(wobbly_polygon([(hip_x, hip_y), (58.0, hip_y + 22.0), (66.0, -2.0)], fill="none", stroke=stroke_color, width=lw, closed=False, seed=f"{seed}_leg2"))
    else:
        parts.append(wobbly_line(hip_x, hip_y, -42.0, 0.0, stroke=stroke_color, width=lw, wobble=2.2, seed=f"{seed}_ll"))
        parts.append(wobbly_line(hip_x, hip_y, 42.0, 0.0, stroke=stroke_color, width=lw, wobble=2.2, seed=f"{seed}_rl"))

    t_rad = math.radians(torso_lean)
    neck_x = hip_x + 167.0 * math.sin(t_rad)
    neck_y = hip_y - 167.0 * math.cos(t_rad)
    sh_x = hip_x + 130.0 * math.sin(t_rad)
    sh_y = hip_y - 130.0 * math.cos(t_rad)
    parts.append(wobbly_line(hip_x, hip_y, neck_x, neck_y, stroke=stroke_color, width=lw, wobble=2.3, seed=f"{seed}_torso"))

    # Arms
    if arms_mode == "typing" or (seated and expression == "stressed"):
        parts.append(wobbly_polygon([(sh_x, sh_y), (sh_x + 42.0, sh_y + 38.0), (sh_x + 92.0, sh_y + 18.0)], fill="none", stroke=stroke_color, width=lw, closed=False, seed=f"{seed}_al"))
        parts.append(wobbly_polygon([(sh_x, sh_y), (sh_x + 52.0, sh_y + 28.0), (sh_x + 104.0, sh_y + 12.0)], fill="none", stroke=stroke_color, width=lw, closed=False, seed=f"{seed}_ar"))
    elif expression == "shocked":
        parts.append(wobbly_polygon([(sh_x, sh_y), (sh_x - 62.0, sh_y - 25.0), (sh_x - 86.0, sh_y - 90.0)], fill="none", stroke=stroke_color, width=lw, closed=False, seed=f"{seed}_al"))
        parts.append(wobbly_polygon([(sh_x, sh_y), (sh_x + 64.0, sh_y - 25.0), (sh_x + 88.0, sh_y - 90.0)], fill="none", stroke=stroke_color, width=lw, closed=False, seed=f"{seed}_ar"))
    elif expression == "thinking":
        parts.append(wobbly_polygon([(sh_x, sh_y), (sh_x - 42.0, sh_y + 42.0), (sh_x - 24.0, sh_y + 92.0)], fill="none", stroke=stroke_color, width=lw, closed=False, seed=f"{seed}_al"))
        parts.append(wobbly_polygon([(sh_x, sh_y), (sh_x + 56.0, sh_y + 24.0), (neck_x + 16.0, neck_y - 18.0)], fill="none", stroke=stroke_color, width=lw, closed=False, seed=f"{seed}_ar"))
    elif arms_mode == "hold_head" or expression in {"stressed", "crying"}:
        parts.append(wobbly_polygon([(sh_x, sh_y), (sh_x - 56.0, sh_y - 18.0), (neck_x - 52.0, neck_y - 54.0)], fill="none", stroke=stroke_color, width=lw, closed=False, seed=f"{seed}_al"))
        parts.append(wobbly_polygon([(sh_x, sh_y), (sh_x + 58.0, sh_y - 18.0), (neck_x + 52.0, neck_y - 54.0)], fill="none", stroke=stroke_color, width=lw, closed=False, seed=f"{seed}_ar"))
    elif expression == "happy":
        parts.append(wobbly_polygon([(sh_x, sh_y), (sh_x - 54.0, sh_y - 36.0), (sh_x - 86.0, sh_y - 84.0)], fill="none", stroke=stroke_color, width=lw, closed=False, seed=f"{seed}_al"))
        parts.append(wobbly_polygon([(sh_x, sh_y), (sh_x + 56.0, sh_y - 36.0), (sh_x + 88.0, sh_y - 84.0)], fill="none", stroke=stroke_color, width=lw, closed=False, seed=f"{seed}_ar"))
    else:
        parts.append(wobbly_polygon([(sh_x, sh_y), (sh_x - 36.0, sh_y + 44.0), (sh_x - 48.0, sh_y + 92.0)], fill="none", stroke=stroke_color, width=lw, closed=False, seed=f"{seed}_al"))
        parts.append(wobbly_polygon([(sh_x, sh_y), (sh_x + 48.0, sh_y + 24.0), (sh_x + 84.0, sh_y - 14.0)], fill="none", stroke=stroke_color, width=lw, closed=False, seed=f"{seed}_ar"))

    # Head (always filled white with dark marker facial features so eyes/brows/mouth pop on dark backgrounds)
    face_ink = INK
    parts.append(f'<g transform="translate({neck_x:.1f}, {neck_y:.1f}) rotate({head_tilt:.1f})">')
    hcx, hcy = 0.0, -58.0
    parts.append(wobbly_circle(hcx, hcy, 58.0, fill=head_fill, stroke=face_ink if head_fill == "#FFFFFF" else stroke_color, width=lw, wobble=2.1, seed=f"{seed}_head"))

    # Persona accessories (hair / glasses)
    if persona in {"researcher", "expert", "study"}:
        parts.append(wobbly_circle(-18.0, hcy - 7.0, 14.0, fill="none", stroke=face_ink, width=3.2, wobble=0.9, seed=f"{seed}_gl"))
        parts.append(wobbly_circle(18.0, hcy - 7.0, 14.0, fill="none", stroke=face_ink, width=3.2, wobble=0.9, seed=f"{seed}_gr"))
        parts.append(wobbly_line(-4.0, hcy - 7.0, 4.0, hcy - 7.0, stroke=face_ink, width=3.0, wobble=0.5, seed=f"{seed}_gb"))
    elif persona in {"character", "dialogue"}:
        parts.append(wobbly_polygon([(-18.0, hcy - 54.0), (-4.0, hcy - 74.0), (8.0, hcy - 56.0), (22.0, hcy - 72.0), (26.0, hcy - 50.0)], fill="none", stroke=stroke_color, width=4.0, closed=False, seed=f"{seed}_hair"))

    # Eyebrows
    by = hcy - 24.0
    if expression in {"stressed", "crying"}:
        parts.append(wobbly_line(-28.0, by - 2.0, -8.0, by + 5.0, stroke=face_ink, width=4.2, wobble=1.0, seed=f"{seed}_ebl"))
        parts.append(wobbly_line(8.0, by + 5.0, 28.0, by - 2.0, stroke=face_ink, width=4.2, wobble=1.0, seed=f"{seed}_ebr"))
    elif expression == "shocked":
        parts.append(wobbly_line(-28.0, by - 9.0, -8.0, by - 13.0, stroke=face_ink, width=4.2, wobble=1.0, seed=f"{seed}_ebl"))
        parts.append(wobbly_line(8.0, by - 13.0, 28.0, by - 9.0, stroke=face_ink, width=4.2, wobble=1.0, seed=f"{seed}_ebr"))
    else:
        parts.append(wobbly_line(-28.0, by, -8.0, by - 3.0, stroke=face_ink, width=4.0, wobble=1.0, seed=f"{seed}_ebl"))
        parts.append(wobbly_line(8.0, by - 3.0, 28.0, by, stroke=face_ink, width=4.0, wobble=1.0, seed=f"{seed}_ebr"))

    # Eyes + dynamic pupils
    ey = hcy - 7.0
    for side in (-1.0, 1.0):
        ex = side * 18.0
        if expression in {"shocked", "stressed", "crying"}:
            parts.append(wobbly_circle(ex, ey, 11.0, fill="#FFFFFF", stroke=face_ink, width=3.5, wobble=0.8, seed=f"{seed}_eye{int(side)}"))
            parts.append(f'<circle cx="{ex + pupil_dx:.1f}" cy="{ey + pupil_dy:.1f}" r="4.2" fill="{face_ink}"/>')
        else:
            parts.append(f'<circle cx="{ex + pupil_dx:.1f}" cy="{ey + pupil_dy:.1f}" r="5.5" fill="{face_ink}"/>')

    # Tears or sweat drops
    if expression == "crying":
        parts.append(f'<path d="M 21 {ey + 11:.1f} Q 13 {ey + 30:.1f} 21 {ey + 38:.1f} Q 29 {ey + 30:.1f} 21 {ey + 11:.1f} Z" fill="{ACCENT_CYAN}" stroke="{face_ink}" stroke-width="2.5"/>')
        parts.append(f'<path d="M -21 {ey + 12:.1f} Q -28 {ey + 27:.1f} -21 {ey + 34:.1f} Q -14 {ey + 27:.1f} -21 {ey + 12:.1f} Z" fill="{ACCENT_CYAN}" stroke="{face_ink}" stroke-width="2.5"/>')
    elif expression == "stressed":
        parts.append(f'<path d="M 46 {hcy - 30:.1f} Q 39 {hcy - 12:.1f} 46 {hcy - 4:.1f} Q 53 {hcy - 12:.1f} 46 {hcy - 30:.1f} Z" fill="{ACCENT_CYAN}" stroke="{face_ink}" stroke-width="2.4"/>')

    # Mouth
    my = hcy + 24.0
    if expression == "shocked":
        parts.append(wobbly_circle(0.0, my + 2.0, 12.0, fill="#FFFFFF", stroke=face_ink, width=3.8, wobble=1.1, seed=f"{seed}_m"))
    elif expression in {"stressed", "crying", "slumped"}:
        parts.append(wobbly_polygon([(-16.0, my + 5.0), (-5.0, my - 3.0), (5.0, my + 2.0), (16.0, my - 2.0)], fill="none", stroke=face_ink, width=4.0, closed=False, seed=f"{seed}_m"))
    elif expression == "happy":
        parts.append(f'<path d="M -17 {my - 2:.1f} Q 0 {my + 16:.1f} 17 {my - 2:.1f}" fill="none" stroke="{face_ink}" stroke-width="4.2" stroke-linecap="round"/>')
    else:
        parts.append(wobbly_line(-14.0, my, 14.0, my, stroke=face_ink, width=3.8, wobble=1.2, seed=f"{seed}_m"))

    # Tremble lines on shocked / stressed
    if expression in {"shocked", "stressed"}:
        parts.append(wobbly_line(-74.0, hcy - 22.0, -78.0, hcy + 14.0, stroke=ACCENT_RED, width=4.0, wobble=2.0, seed=f"{seed}_tr1"))
        parts.append(wobbly_line(74.0, hcy - 22.0, 78.0, hcy + 14.0, stroke=ACCENT_RED, width=4.0, wobble=2.0, seed=f"{seed}_tr2"))

    parts.append("</g></g>")
    return "\n".join(parts)


def draw_icon_svg(
    topic: str,
    cx: float,
    cy: float,
    size: float = 240.0,
    dark_bg: bool = False,
    seed: str | int = "icon",
) -> str:
    """Draw a clean, unboxed hand-drawn icon (no UI card frame or red pill banner)."""
    stroke = "#F5F7FA" if dark_bg else INK
    paper = "#1F2C4D" if dark_bg else "#FFFFFF"
    t = topic.lower()
    s = size / 240.0
    parts: list[str] = [f'<g transform="translate({cx:.1f}, {cy:.1f}) scale({s:.3f})">']

    if any(k in t for k in ("coffee", "cup", "spill", "cafe")):
        parts.append(wobbly_polygon([(-70, -50), (60, -50), (42, 75), (-52, 75)], fill="#C69C6D", stroke=stroke, width=6.0, seed=f"{seed}_cup"))
        parts.append(wobbly_circle(70, 5, 24, fill="none", stroke=stroke, width=6.0, seed=f"{seed}_h"))
        parts.append(f'<ellipse cx="-5" cy="-50" rx="65" ry="16" fill="#5D3A1A" stroke="{stroke}" stroke-width="5"/>')
        parts.append(f'<ellipse cx="45" cy="95" rx="85" ry="18" fill="#6B4423" stroke="{stroke}" stroke-width="4" opacity="0.9"/>')
    elif any(k in t for k in ("tear", "cry", "water", "drop", "relief")):
        parts.append(f'<path d="M 0 -105 Q -72 15 0 95 Q 72 15 0 -105 Z" fill="{ACCENT_CYAN}" stroke="{stroke}" stroke-width="7" stroke-linejoin="round"/>')
        parts.append(wobbly_line(-22, 10, -14, 48, stroke="#FFFFFF", width=5.5, wobble=1.5, seed=f"{seed}_shine"))
    elif any(k in t for k in ("clock", "time", "second", "5pm", "5:00", "2am", "hour", "year")):
        parts.append(wobbly_circle(0, 0, 104, fill=paper, stroke=stroke, width=7.0, seed=f"{seed}_clk"))
        parts.append(wobbly_circle(0, 0, 86, fill="none", stroke=ACCENT_RED, width=4.0, seed=f"{seed}_clki"))
        parts.append(wobbly_line(0, 0, 0, -64, stroke=stroke, width=7.5, wobble=1.5, seed=f"{seed}_h1"))
        parts.append(wobbly_line(0, 0, 56, 32, stroke=ACCENT_RED, width=7.5, wobble=1.5, seed=f"{seed}_h2"))
        parts.append(f'<circle cx="0" cy="0" r="8" fill="{stroke}"/>')
    elif any(k in t for k in ("email", "inbox", "slack", "text", "message", "form")):
        parts.append(wobbly_rect(-105, -72, 210, 144, fill=paper, stroke=stroke, width=6.5, seed=f"{seed}_env"))
        parts.append(wobbly_polygon([(-105, -68), (0, 14), (105, -68)], fill="none", stroke=stroke, width=6.0, closed=False, seed=f"{seed}_flap"))
        parts.append(wobbly_circle(92, -62, 28, fill=ACCENT_RED, stroke=stroke, width=5.0, seed=f"{seed}_bdg"))
        parts.append(marker_text(92, -52, "!", size=36, fill="#FFFFFF"))
    elif any(k in t for k in ("brain", "amygdala", "pfc", "dopamine", "nervous", "neuron")):
        parts.append(wobbly_circle(-34, 0, 62, fill="#F3D6C6", stroke=stroke, width=6.0, seed=f"{seed}_bl"))
        parts.append(wobbly_circle(34, 0, 62, fill="#F7C7C3", stroke=ACCENT_RED, width=6.0, seed=f"{seed}_br"))
        parts.append(wobbly_polygon([(-16, -24), (12, -5), (-10, 16), (22, 42)], fill="none", stroke=ACCENT_AMBER, width=7.0, closed=False, seed=f"{seed}_bolt"))
    elif any(k in t for k in ("lock", "wall", "freeze", "stuck", "shut")):
        parts.append(f'<path d="M -48 -18 L -48 -64 A 48 48 0 0 1 48 -64 L 48 -18" fill="none" stroke="{stroke}" stroke-width="14" stroke-linecap="round"/>')
        parts.append(wobbly_rect(-76, -20, 152, 118, fill=ACCENT_RED, stroke=stroke, width=6.5, seed=f"{seed}_lk"))
        parts.append(f'<circle cx="0" cy="30" r="14" fill="{INK}"/>')
        parts.append(wobbly_line(0, 38, 0, 72, stroke=INK, width=10.0, wobble=1.0, seed=f"{seed}_kh"))
    elif any(k in t for k in ("ram", "battery", "full", "overflow", "bucket", "load", "stress")):
        parts.append(wobbly_polygon([(-84, -85), (84, -85), (64, 92), (-64, 92)], fill=paper, stroke=stroke, width=7.0, seed=f"{seed}_bkt"))
        parts.append(wobbly_polygon([(-75, -52), (75, -52), (59, 85), (-59, 85)], fill=ACCENT_RED, stroke="none", width=1.0, seed=f"{seed}_liq"))
        parts.append(f'<path d="M -84 -85 Q -108 -30 -92 18" fill="none" stroke="{ACCENT_CYAN}" stroke-width="10" stroke-linecap="round"/>')
        parts.append(f'<path d="M 84 -85 Q 108 -30 92 18" fill="none" stroke="{ACCENT_CYAN}" stroke-width="10" stroke-linecap="round"/>')
    else:
        parts.append(wobbly_polygon([(-18, -96), (26, -18), (-6, -12), (22, 92), (-36, 12), (-2, 6)], fill=ACCENT_AMBER, stroke=stroke, width=6.0, seed=f"{seed}_sp"))

    parts.append("</g>")
    return "\n".join(parts)
