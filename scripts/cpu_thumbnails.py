#!/usr/bin/env python3
"""100% CPU High-CTR Thumbnail Engine for YouTube Long-Form (1280x720) and Shorts (1080x1920).

Zero GPU, zero paid/external AI image APIs. Uses deterministic layout rotation across
4 proven high-CTR YouTube compositions (Split Contrast, Left Hook + Pointer Arrow,
Dark-Mode Spotlight Zoom, Bright Comic Burst) plus Shorts safe-zone cover generation.

Renders crisp hand-drawn SVG characters/props via resvg or cairosvg when installed,
with a clean pure-Pillow vector fallback so it works on any CPU runner.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFilter, ImageFont

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

try:
    import hand_drawn as hd  # noqa: E402
except Exception:
    hd = None  # type: ignore[assignment]

BASE_DIR = SCRIPT_DIR.parent
LONG_W, LONG_H = 1280, 720
SHORT_W, SHORT_H = 1080, 1920
MAX_HOOK_WORDS = 4

LAYOUT_MODES = (
    "left_hook_arrow",
    "split_contrast",
    "spotlight_zoom",
    "comic_burst",
)

# High-CTR color palettes (background_a, background_b, accent_primary, accent_secondary, text_main)
PALETTES: tuple[dict[str, str], ...] = (
    {
        "name": "midnight_gold",
        "bg1": "#0D1321",
        "bg2": "#1D2D44",
        "accent": "#FFE600",
        "accent2": "#FF3B5C",
        "text": "#FFFFFF",
        "dark": "1",
    },
    {
        "name": "crimson_clash",
        "bg1": "#1A0B16",
        "bg2": "#3B0F24",
        "accent": "#FFD400",
        "accent2": "#00E5FF",
        "text": "#FFFFFF",
        "dark": "1",
    },
    {
        "name": "electric_cobalt",
        "bg1": "#0A192F",
        "bg2": "#173766",
        "accent": "#00F5D4",
        "accent2": "#FFBE0B",
        "text": "#FFFFFF",
        "dark": "1",
    },
    {
        "name": "emerald_lab",
        "bg1": "#0B2027",
        "bg2": "#1A434E",
        "accent": "#FFE600",
        "accent2": "#FF6B6B",
        "text": "#FFFFFF",
        "dark": "1",
    },
    {
        "name": "comic_sunburst",
        "bg1": "#FFF2B2",
        "bg2": "#FFD166",
        "accent": "#FF2E55",
        "accent2": "#1D3557",
        "text": "#FFE600",
        "dark": "0",
    },
    {
        "name": "violet_pulse",
        "bg1": "#180D2B",
        "bg2": "#361C63",
        "accent": "#FFE600",
        "accent2": "#FF4D8D",
        "text": "#FFFFFF",
        "dark": "1",
    },
)

CANDIDATE_BOLD_FONTS = (
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
    "/usr/share/fonts/truetype/msttcorefonts/Impact.ttf",
    "/System/Library/Fonts/Supplemental/Impact.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "C:/Windows/Fonts/impact.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
)

STOPWORDS = {
    "why", "you", "your", "the", "a", "an", "in", "on", "of", "to", "for",
    "at", "and", "or", "is", "are", "so", "how", "what", "when", "that",
    "this", "with", "from", "about", "really", "actually", "explained",
}


@dataclass(frozen=True)
class CpuThumbConfig:
    slug: str
    hook: str
    sub_badge: str = ""
    layout: str = "left_hook_arrow"
    palette_idx: int = 0
    expression: str = "shocked"
    metaphor: str = "brain"
    persona: str = "narrator"
    cta_badge: str = ""  # e.g. "FULL VIDEO" for teaser Shorts
    bg_path: Path | None = None  # optional AI (FLUX) background, center-cropped to 1080x1920


def _hex_rgb(code: str) -> tuple[int, int, int]:
    h = code.strip().lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def _hex_rgba(code: str, alpha: int = 255) -> tuple[int, int, int, int]:
    r, g, b = _hex_rgb(code)
    return (r, g, b, alpha)


def load_bold_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for fp in CANDIDATE_BOLD_FONTS:
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, size)
            except OSError:
                continue
    return ImageFont.load_default()


def derive_hook_words(title: str, explicit_hook: str = "", max_words: int = 3) -> str:
    """Produce a punchy 1-3 word uppercase hook that does NOT lazily repeat the full title."""
    raw = " ".join(str(explicit_hook or "").strip().split())
    if raw:
        words = raw.split()[:max_words]
        return " ".join(words).upper()

    m_num = re.search(r"\b(\d+(?::\d{2})?\s*(?:AM|PM|SEC|SECONDS|MIN|DAYS|%|X)?)\b", title, re.I)
    tokens = [w for w in re.findall(r"[A-Za-z0-9']+", title) if w.lower() not in STOPWORDS]
    chosen: list[str] = []
    if m_num:
        num_tok = m_num.group(1).strip().upper()
        chosen.extend(num_tok.split()[:2])
    for tok in tokens:
        up = tok.upper()
        if up not in chosen and len(chosen) < max_words:
            chosen.append(up)
    if not chosen:
        return "BRAIN TRAP"
    hook = " ".join(chosen[:max_words])
    if len(chosen) <= 2 and not hook.endswith(("?", "!")):
        hook += "?"
    return hook


def infer_metaphor_and_expression(text: str) -> tuple[str, str]:
    low = text.lower()
    if any(k in low for k in ("time", "clock", "5 pm", "2 am", "night", "morning", "sleep", "wait")):
        metaphor = "clock"
    elif any(k in low for k in ("phone", "scroll", "screen", "dopamine", "notification")):
        metaphor = "phone"
    elif any(k in low for k in ("lock", "trap", "secret", "hidden", "freeze", "stuck")):
        metaphor = "lock"
    elif any(k in low for k in ("money", "buy", "price", "cost", "choice")):
        metaphor = "scale"
    else:
        metaphor = "brain"

    if any(k in low for k in ("cry", "sad", "hurt", "cringe", "embarrass")):
        expr = "stressed"
    elif any(k in low for k in ("calm", "silent", "quiet", "peace", "focus")):
        expr = "curious"
    else:
        expr = "shocked"
    return metaphor, expr


def _stable_index(slug: str, salt: str, modulo: int) -> int:
    digest = hashlib.sha256(f"{slug}:{salt}".encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % max(1, modulo)


def _rasterize_svg(svg_text: str, width: int, height: int) -> Image.Image | None:
    """Rasterize SVG to RGBA Image via resvg or cairosvg if available."""
    resvg_bin = shutil.which("resvg")
    if resvg_bin:
        try:
            with tempfile.TemporaryDirectory() as tmp:
                svg_p = Path(tmp) / "art.svg"
                png_p = Path(tmp) / "art.png"
                svg_p.write_text(svg_text, encoding="utf-8")
                subprocess.run(
                    [resvg_bin, "--width", str(width), "--height", str(height), str(svg_p), str(png_p)],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                with Image.open(png_p) as im:
                    return im.convert("RGBA")
        except Exception:
            pass
    try:
        import cairosvg  # type: ignore

        png_bytes = cairosvg.svg2png(
            bytestring=svg_text.encode("utf-8"),
            output_width=width,
            output_height=height,
        )
        with Image.open(io.BytesIO(png_bytes)) as im:
            return im.convert("RGBA")
    except Exception:
        return None


def _draw_radial_glow(canvas: Image.Image, cx: int, cy: int, radius: int, color_hex: str, max_alpha: int = 125) -> None:
    glow = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(glow)
    r, g, b = _hex_rgb(color_hex)
    steps = 10
    for i in range(steps, 0, -1):
        frac = i / steps
        rad = int(radius * frac)
        alpha = int(max_alpha * ((1.0 - frac) ** 1.6 + 0.08))
        alpha = max(4, min(max_alpha, alpha))
        draw.ellipse((cx - rad, cy - rad, cx + rad, cy + rad), fill=(r, g, b, alpha))
    glow = glow.filter(ImageFilter.GaussianBlur(radius=max(12, radius // 8)))
    canvas.alpha_composite(glow)


def _draw_gradient_bg(w: int, h: int, c1_hex: str, c2_hex: str, diagonal: bool = False) -> Image.Image:
    import numpy as np

    c1 = np.array(_hex_rgb(c1_hex), dtype=np.float32)
    c2 = np.array(_hex_rgb(c2_hex), dtype=np.float32)
    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    if diagonal:
        xx = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
        t = (0.55 * xx + 0.45 * yy)[..., None]
    else:
        t = np.broadcast_to(yy, (h, w))[..., None]
    rgb = np.clip(c1 + (c2 - c1) * t, 0, 255).astype(np.uint8)
    alpha = np.full((h, w, 1), 255, dtype=np.uint8)
    rgba = np.concatenate([rgb, alpha], axis=2)
    return Image.fromarray(rgba, mode="RGBA")


def _draw_halftone_pattern(canvas: Image.Image, color_rgba: tuple[int, int, int, int], step: int = 32, dot_r: int = 3) -> None:
    layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    w, h = canvas.size
    for y in range(step // 2, h, step):
        offset = (step // 2) if ((y // step) % 2 == 1) else 0
        for x in range(offset, w, step):
            d.ellipse((x - dot_r, y - dot_r, x + dot_r, y + dot_r), fill=color_rgba)
    canvas.alpha_composite(layer)


def _draw_curved_pointer_arrow(
    canvas: Image.Image,
    start: tuple[int, int],
    ctrl: tuple[int, int],
    end: tuple[int, int],
    color_hex: str = "#FF2E55",
    width: int = 16,
) -> None:
    """Draw a high-CTR curved YouTube pointer arrow with crisp black outline."""
    pts: list[tuple[float, float]] = []
    steps = 32
    for i in range(steps + 1):
        t = i / steps
        mt = 1.0 - t
        px = mt * mt * start[0] + 2 * mt * t * ctrl[0] + t * t * end[0]
        py = mt * mt * start[1] + 2 * mt * t * ctrl[1] + t * t * end[1]
        pts.append((px, py))

    layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    d.line(pts, fill=(10, 12, 16, 240), width=width + 10, joint="curve")
    d.line(pts, fill=_hex_rgba(color_hex, 255), width=width, joint="curve")

    dx = pts[-1][0] - pts[-4][0]
    dy = pts[-1][1] - pts[-4][1]
    ang = math.atan2(dy, dx)
    head_len = width * 2.5
    spread = 0.52
    tip = pts[-1]
    left = (tip[0] - head_len * math.cos(ang - spread), tip[1] - head_len * math.sin(ang - spread))
    right = (tip[0] - head_len * math.cos(ang + spread), tip[1] - head_len * math.sin(ang + spread))
    d.polygon([tip, left, right], fill=_hex_rgba(color_hex, 255), outline=(10, 12, 16, 245))
    canvas.alpha_composite(layer)


def _draw_pillow_hero_character(
    canvas: Image.Image,
    cx: int,
    cy: int,
    scale: float,
    expression: str,
    accent_hex: str,
    dark_bg: bool,
) -> None:
    """Clean, expressive pure-Pillow Ink Explainer character fallback when SVG rasterizer is absent."""
    layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    ink = (15, 18, 24, 255)
    head_r = int(86 * scale)
    lw = max(6, int(10 * scale))

    if dark_bg:
        halo_r = int(head_r * 1.28)
        d.ellipse((cx - halo_r, cy - halo_r, cx + halo_r, cy + halo_r), fill=_hex_rgba(accent_hex, 70))

    torso_top = cy + head_r - int(4 * scale)
    torso_bot = cy + int(280 * scale)
    d.rounded_rectangle(
        (cx - int(82 * scale), torso_top, cx + int(82 * scale), torso_bot),
        radius=int(48 * scale),
        fill=(248, 250, 252, 255),
        outline=ink,
        width=lw,
    )
    d.polygon(
        [
            (cx, torso_top + int(10 * scale)),
            (cx - int(18 * scale), torso_top + int(75 * scale)),
            (cx, torso_top + int(115 * scale)),
            (cx + int(18 * scale), torso_top + int(75 * scale)),
        ],
        fill=_hex_rgba(accent_hex, 255),
        outline=ink,
    )

    if expression in {"shocked", "stressed", "crying"}:
        for side in (-1, 1):
            hx = cx + side * int(102 * scale)
            hy = cy + int(16 * scale)
            d.line(
                [(cx + side * int(74 * scale), torso_top + int(70 * scale)), (hx, hy)],
                fill=ink,
                width=lw + 2,
            )
            hr = int(22 * scale)
            d.ellipse((hx - hr, hy - hr, hx + hr, hy + hr), fill=(255, 255, 255, 255), outline=ink, width=lw - 2)

    d.ellipse((cx - head_r, cy - head_r, cx + head_r, cy + head_r), fill=(255, 255, 255, 255), outline=ink, width=lw)

    eye_dx = int(28 * scale)
    eye_y = cy - int(12 * scale)
    eye_r = int(17 * scale) if expression == "shocked" else int(13 * scale)
    for side in (-1, 1):
        ex = cx + side * eye_dx
        d.ellipse((ex - eye_r, eye_y - eye_r, ex + eye_r, eye_y + eye_r), fill=(255, 255, 255, 255), outline=ink, width=max(4, lw // 2))
        pr = max(4, int(6 * scale))
        d.ellipse((ex - pr + int(3 * scale), eye_y - pr, ex + pr + int(3 * scale), eye_y + pr), fill=ink)
        brow_y = eye_y - eye_r - int(14 * scale)
        if expression == "shocked":
            d.arc((ex - eye_r, brow_y - int(8 * scale), ex + eye_r, brow_y + int(14 * scale)), 190, 350, fill=ink, width=max(4, lw // 2))
        else:
            d.line([(ex - eye_r, brow_y + (side * -6)), (ex + eye_r, brow_y + (side * 6))], fill=ink, width=max(4, lw // 2))

    my = cy + int(34 * scale)
    if expression == "shocked":
        d.ellipse((cx - int(18 * scale), my - int(22 * scale), cx + int(18 * scale), my + int(22 * scale)), fill=(25, 28, 35, 255), outline=ink, width=max(3, lw // 2))
    elif expression == "stressed":
        d.arc((cx - int(26 * scale), my - int(8 * scale), cx + int(26 * scale), my + int(24 * scale)), 195, 345, fill=ink, width=max(5, lw // 2))
    else:
        d.arc((cx - int(26 * scale), my - int(18 * scale), cx + int(26 * scale), my + int(18 * scale)), 15, 165, fill=ink, width=max(5, lw // 2))

    for ang_deg in (-145, -120, -60, -35):
        ang = math.radians(ang_deg)
        r1 = head_r + int(18 * scale)
        r2 = head_r + int(48 * scale)
        d.line(
            [(cx + r1 * math.cos(ang), cy + r1 * math.sin(ang)), (cx + r2 * math.cos(ang), cy + r2 * math.sin(ang))],
            fill=_hex_rgba(accent_hex, 255),
            width=max(5, int(7 * scale)),
        )

    canvas.alpha_composite(layer)


def _draw_pillow_prop(canvas: Image.Image, cx: int, cy: int, size: int, metaphor: str, accent_hex: str) -> None:
    """Clean glowing focal prop (brain/clock/lock/phone/scale) fallback in pure Pillow."""
    layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    ink = (15, 18, 24, 255)
    r = size // 2
    d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=_hex_rgba(accent_hex, 235), outline=ink, width=8)
    inner_r = int(r * 0.72)
    if metaphor == "clock":
        d.ellipse((cx - inner_r, cy - inner_r, cx + inner_r, cy + inner_r), fill=(255, 255, 255, 255), outline=ink, width=7)
        d.line([(cx, cy), (cx, cy - int(inner_r * 0.62))], fill=ink, width=9)
        d.line([(cx, cy), (cx + int(inner_r * 0.45), cy + int(inner_r * 0.15))], fill=(220, 38, 38, 255), width=8)
        d.ellipse((cx - 8, cy - 8, cx + 8, cy + 8), fill=ink)
    elif metaphor == "lock":
        bw, bh = int(r * 0.9), int(r * 0.72)
        d.arc((cx - bw // 3, cy - bh, cx + bw // 3, cy - bh // 6), 180, 360, fill=ink, width=12)
        d.rounded_rectangle((cx - bw // 2, cy - bh // 3, cx + bw // 2, cy + bh // 2), radius=14, fill=(255, 255, 255, 255), outline=ink, width=7)
        d.ellipse((cx - 10, cy - 4, cx + 10, cy + 16), fill=ink)
    elif metaphor == "phone":
        pw, ph = int(r * 0.68), int(r * 1.15)
        d.rounded_rectangle((cx - pw // 2, cy - ph // 2, cx + pw // 2, cy + ph // 2), radius=18, fill=(25, 32, 46, 255), outline=ink, width=7)
        d.rounded_rectangle((cx - pw // 2 + 12, cy - ph // 2 + 22, cx + pw // 2 - 12, cy + ph // 2 - 22), radius=8, fill=(56, 189, 248, 255))
    else:
        lobe_r = int(inner_r * 0.65)
        d.ellipse((cx - lobe_r - 12, cy - lobe_r, cx + 12, cy + lobe_r), fill=(255, 138, 165, 255), outline=ink, width=7)
        d.ellipse((cx - 12, cy - lobe_r, cx + lobe_r + 12, cy + lobe_r), fill=(255, 138, 165, 255), outline=ink, width=7)
        d.line([(cx, cy - lobe_r + 8), (cx, cy + lobe_r - 8)], fill=ink, width=6)
        bolt = [(cx + 8, cy - lobe_r - 12), (cx - 16, cy + 2), (cx + 4, cy + 2), (cx - 12, cy + lobe_r + 12), (cx + 22, cy - 6), (cx + 2, cy - 6)]
        d.polygon(bolt, fill=(255, 230, 0, 255), outline=ink)
    canvas.alpha_composite(layer)


def _draw_subject_art(
    canvas: Image.Image,
    *,
    char_xy: tuple[int, int],
    char_scale: float,
    prop_xy: tuple[int, int],
    prop_size: int,
    cfg: CpuThumbConfig,
    accent_hex: str,
    dark_bg: bool,
) -> None:
    """Render SVG character + prop via hand_drawn.py if rasterizer available, else Pillow vector."""
    w, h = canvas.size
    if hd is not None:
        svg_parts = [
            hd.draw_icon_svg(
                cfg.metaphor,
                cx=float(prop_xy[0]),
                cy=float(prop_xy[1]),
                size=float(prop_size),
                dark_bg=dark_bg,
                seed=f"{cfg.slug}_{cfg.layout}_prop",
            ),
            hd.draw_stickman_svg(
                cx=float(char_xy[0]),
                ground_y=float(char_xy[1] + int(245 * char_scale)),
                scale=char_scale,
                expression=cfg.expression,
                persona=cfg.persona,
                pupil_dx=4.0,
                pupil_dy=-1.0,
                seed=f"{cfg.slug}_{cfg.layout}_char",
                stroke_color="#111318",
                head_fill="#FFFFFF",
                arms_mode="hold_head" if cfg.expression in {"shocked", "stressed", "crying"} else "default",
            ),
        ]
        svg_doc = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">\n'
            + "\n".join(svg_parts)
            + "\n</svg>"
        )
        raster = _rasterize_svg(svg_doc, w, h)
        if raster is not None:
            canvas.alpha_composite(raster)
            return

    _draw_pillow_prop(canvas, prop_xy[0], prop_xy[1], prop_size, cfg.metaphor, accent_hex)
    _draw_pillow_hero_character(canvas, char_xy[0], char_xy[1], char_scale, cfg.expression, accent_hex, dark_bg)


def _wrap_hook_lines(hook: str, max_lines: int = 2) -> list[str]:
    words = hook.strip().upper().split()
    if len(words) <= 1 or max_lines <= 1:
        return [" ".join(words)] if words else []
    if len(words) == 2:
        return [words[0], words[1]]
    if len(words) == 3:
        if len(words[0]) + len(words[1]) <= len(words[2]) + 3:
            return [f"{words[0]} {words[1]}", words[2]]
        return [words[0], f"{words[1]} {words[2]}"]
    return [" ".join(words[:2]), " ".join(words[2:4])]


def _draw_stacked_headline(
    canvas: Image.Image,
    lines: list[str],
    *,
    box_x: int,
    box_y: int,
    box_w: int,
    align: str = "left",
    line_colors: tuple[str, ...] = ("#FFFFFF", "#FFE600"),
    max_font: int = 136,
    min_font: int = 56,
) -> int:
    """Render bold outlined stacked headline with soft drop shadow. Returns bottom Y."""
    if not lines:
        return box_y
    probe = ImageDraw.Draw(Image.new("RGBA", (canvas.width, 320), (0, 0, 0, 0)))

    chosen_size = min_font
    for sz in range(max_font, min_font - 1, -4):
        fnt = load_bold_font(sz)
        sw = max(8, int(round(sz * 0.10)))
        if all((probe.textbbox((0, 0), ln, font=fnt, stroke_width=sw)[2] - probe.textbbox((0, 0), ln, font=fnt, stroke_width=sw)[0]) <= box_w for ln in lines):
            chosen_size = sz
            break

    font = load_bold_font(chosen_size)
    stroke_w = max(8, int(round(chosen_size * 0.10)))
    shadow_layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    text_layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    sd = ImageDraw.Draw(shadow_layer)
    td = ImageDraw.Draw(text_layer)

    cur_y = box_y
    line_gap = int(chosen_size * 0.16)
    for idx, ln in enumerate(lines):
        bb = probe.textbbox((0, 0), ln, font=font, stroke_width=stroke_w)
        tw = bb[2] - bb[0]
        th = bb[3] - bb[1]
        if align == "center":
            tx = box_x + (box_w - tw) // 2 - bb[0]
        elif align == "right":
            tx = box_x + box_w - tw - bb[0]
        else:
            tx = box_x - bb[0]
        ty = cur_y - bb[1]
        col = _hex_rgba(line_colors[idx % len(line_colors)], 255)

        sd.text((tx + 5, ty + 8), ln, font=font, fill=(0, 0, 0, 220), stroke_width=stroke_w + 3, stroke_fill=(0, 0, 0, 220))
        td.text((tx, ty), ln, font=font, fill=col, stroke_width=stroke_w, stroke_fill=(10, 12, 16, 255))
        cur_y += th + line_gap

    shadow_layer = shadow_layer.filter(ImageFilter.GaussianBlur(radius=8))
    canvas.alpha_composite(shadow_layer)
    canvas.alpha_composite(text_layer)
    return cur_y


def _draw_pill_badge(
    canvas: Image.Image,
    text: str,
    *,
    x: int,
    y: int,
    bg_hex: str,
    fg_hex: str = "#0B0F19",
    font_size: int = 34,
    center_x: bool = False,
) -> None:
    if not text.strip():
        return
    clean = text.strip().upper()
    font = load_bold_font(font_size)
    layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    bb = d.textbbox((0, 0), clean, font=font)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    pad_x, pad_y = 26, 14
    pw, ph = tw + pad_x * 2, th + pad_y * 2
    rx = (x - pw // 2) if center_x else x
    d.rounded_rectangle((rx + 4, y + 6, rx + pw + 4, y + ph + 6), radius=18, fill=(0, 0, 0, 160))
    d.rounded_rectangle((rx, y, rx + pw, y + ph), radius=18, fill=_hex_rgba(bg_hex, 255), outline=(10, 12, 16, 255), width=5)
    d.text((rx + pad_x - bb[0], y + pad_y - bb[1]), clean, font=font, fill=_hex_rgba(fg_hex, 255))
    canvas.alpha_composite(layer)


def render_long_thumbnail(cfg: CpuThumbConfig, out_path: Path) -> Path:
    """Render a high-CTR 1280x720 long-form YouTube thumbnail on 100% CPU."""
    pal = PALETTES[cfg.palette_idx % len(PALETTES)]
    dark_bg = pal["dark"] == "1"
    layout = cfg.layout if cfg.layout in LAYOUT_MODES else LAYOUT_MODES[0]
    lines = _wrap_hook_lines(cfg.hook, max_lines=2)

    if layout == "split_contrast":
        canvas = Image.new("RGBA", (LONG_W, LONG_H), _hex_rgba("#1A0B16"))
        d = ImageDraw.Draw(canvas)
        d.polygon([(0, 0), (695, 0), (585, LONG_H), (0, LONG_H)], fill=_hex_rgba("#1E1028"))
        d.polygon([(695, 0), (LONG_W, 0), (LONG_W, LONG_H), (585, LONG_H)], fill=_hex_rgba("#0D2B3E"))
        _draw_radial_glow(canvas, 300, 420, 290, "#FF2E55", max_alpha=105)
        _draw_radial_glow(canvas, 960, 410, 310, "#00E5FF", max_alpha=110)
        _draw_halftone_pattern(canvas, (255, 255, 255, 16), step=34, dot_r=3)
        d = ImageDraw.Draw(canvas)
        d.line([(695, 0), (585, LONG_H)], fill=(10, 12, 16, 255), width=20)
        d.line([(695, 0), (585, LONG_H)], fill=_hex_rgba("#FFE600", 255), width=10)

        _draw_subject_art(
            canvas,
            char_xy=(310, 430),
            char_scale=1.32,
            prop_xy=(955, 425),
            prop_size=290,
            cfg=cfg,
            accent_hex="#00F5D4",
            dark_bg=True,
        )
        _draw_stacked_headline(
            canvas,
            lines,
            box_x=48,
            box_y=36,
            box_w=LONG_W - 96,
            align="center",
            line_colors=("#FFE600", "#FFFFFF"),
            max_font=122,
        )
        _draw_pill_badge(canvas, "REALITY", x=955, y=612, bg_hex="#00F5D4", fg_hex="#0A1220", font_size=30, center_x=True)

    elif layout == "spotlight_zoom":
        canvas = _draw_gradient_bg(LONG_W, LONG_H, pal["bg1"], pal["bg2"], diagonal=True)
        _draw_radial_glow(canvas, 920, 380, 420, pal["accent"], max_alpha=125)
        _draw_radial_glow(canvas, 250, 260, 300, pal["accent2"], max_alpha=75)
        _draw_halftone_pattern(canvas, (255, 255, 255, 18), step=30, dot_r=3)

        _draw_subject_art(
            canvas,
            char_xy=(830, 420),
            char_scale=1.55,
            prop_xy=(1085, 250),
            prop_size=225,
            cfg=cfg,
            accent_hex=pal["accent"],
            dark_bg=True,
        )
        bottom_y = _draw_stacked_headline(
            canvas,
            lines,
            box_x=56,
            box_y=120,
            box_w=640,
            align="left",
            line_colors=("#FFFFFF", pal["accent"]),
            max_font=138,
        )
        if cfg.sub_badge:
            _draw_pill_badge(canvas, cfg.sub_badge, x=58, y=min(560, bottom_y + 18), bg_hex=pal["accent2"], fg_hex="#FFFFFF", font_size=32)

    elif layout == "comic_burst":
        canvas = _draw_gradient_bg(LONG_W, LONG_H, "#FFF4C2", "#FFD166", diagonal=False)
        burst = Image.new("RGBA", (LONG_W, LONG_H), (0, 0, 0, 0))
        bd = ImageDraw.Draw(burst)
        cx, cy = 780, 410
        for i in range(0, 24, 2):
            a1 = math.radians(i * 15)
            a2 = math.radians((i + 1) * 15)
            rad = 1100
            bd.polygon([(cx, cy), (cx + rad * math.cos(a1), cy + rad * math.sin(a1)), (cx + rad * math.cos(a2), cy + rad * math.sin(a2))], fill=(255, 255, 255, 95))
        canvas.alpha_composite(burst)
        _draw_subject_art(
            canvas,
            char_xy=(440, 445),
            char_scale=1.45,
            prop_xy=(920, 415),
            prop_size=290,
            cfg=cfg,
            accent_hex="#FF2E55",
            dark_bg=False,
        )
        _draw_curved_pointer_arrow(canvas, (625, 315), (725, 255), (805, 345), color_hex="#FF2E55", width=16)
        _draw_stacked_headline(
            canvas,
            lines,
            box_x=48,
            box_y=32,
            box_w=LONG_W - 96,
            align="center",
            line_colors=("#FFE600", "#FFFFFF"),
            max_font=128,
        )

    else:
        canvas = _draw_gradient_bg(LONG_W, LONG_H, pal["bg1"], pal["bg2"], diagonal=True)
        _draw_radial_glow(canvas, 940, 390, 380, pal["accent"], max_alpha=125)
        _draw_halftone_pattern(canvas, (255, 255, 255, 16), step=32, dot_r=3)

        _draw_subject_art(
            canvas,
            char_xy=(890, 430),
            char_scale=1.48,
            prop_xy=(1095, 235),
            prop_size=215,
            cfg=cfg,
            accent_hex=pal["accent"],
            dark_bg=dark_bg,
        )
        bottom_y = _draw_stacked_headline(
            canvas,
            lines,
            box_x=54,
            box_y=115,
            box_w=645,
            align="left",
            line_colors=(pal["accent"], "#FFFFFF"),
            max_font=140,
        )
        _draw_curved_pointer_arrow(
            canvas,
            start=(470, min(585, bottom_y + 52)),
            ctrl=(625, min(610, bottom_y + 70)),
            end=(735, 455),
            color_hex=pal["accent2"],
            width=18,
        )
        if cfg.sub_badge:
            _draw_pill_badge(canvas, cfg.sub_badge, x=56, y=min(570, bottom_y + 20), bg_hex=pal["accent"], fg_hex="#0B0F19", font_size=30)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("RGB").save(out_path, format="PNG", optimize=True)
    return out_path


def render_short_cover(cfg: CpuThumbConfig, out_path: Path) -> Path:
    """Render a high-CTR 1080x1920 vertical YouTube Shorts cover respecting Shorts UI safe zones."""
    pal = PALETTES[cfg.palette_idx % len(PALETTES)]
    canvas = None
    if cfg.bg_path is not None and Path(cfg.bg_path).exists():
        try:
            from PIL import Image as _PILImage

            with _PILImage.open(cfg.bg_path) as _bg:
                _bg = _bg.convert("RGB")
                _scale = max(SHORT_W / _bg.width, SHORT_H / _bg.height)
                _bg = _bg.resize((int(_bg.width * _scale + 0.5), int(_bg.height * _scale + 0.5)), _PILImage.Resampling.LANCZOS)
                _x0 = (_bg.width - SHORT_W) // 2
                _y0 = (_bg.height - SHORT_H) // 2
                canvas = _bg.crop((_x0, _y0, _x0 + SHORT_W, _y0 + SHORT_H))
            # Slight darkening so the hook headline stays legible over AI art.
            canvas = canvas.convert("RGBA")
            _shade = _PILImage.new("RGBA", canvas.size, (8, 10, 18, 255))
            canvas = _PILImage.blend(canvas, _shade, 0.18)
        except Exception:
            canvas = None
    if canvas is None:
        canvas = _draw_gradient_bg(SHORT_W, SHORT_H, pal["bg1"], pal["bg2"], diagonal=True)
        _draw_radial_glow(canvas, SHORT_W // 2, 420, 340, pal["accent2"], max_alpha=75)
    _draw_radial_glow(canvas, SHORT_W // 2, 1020, 460, pal["accent"], max_alpha=130)
    _draw_halftone_pattern(canvas, (255, 255, 255, 16), step=36, dot_r=3)

    lines = _wrap_hook_lines(cfg.hook, max_lines=2)
    bottom_y = _draw_stacked_headline(
        canvas,
        lines,
        box_x=64,
        box_y=290,
        box_w=SHORT_W - 140,
        align="center",
        line_colors=(pal["accent"], "#FFFFFF"),
        max_font=136,
    )

    _draw_subject_art(
        canvas,
        char_xy=(440, 1070),
        char_scale=1.62,
        prop_xy=(760, 880),
        prop_size=265,
        cfg=cfg,
        accent_hex=pal["accent"],
        dark_bg=True,
    )

    _draw_curved_pointer_arrow(
        canvas,
        start=(330, min(790, bottom_y + 45)),
        ctrl=(480, min(830, bottom_y + 90)),
        end=(615, 870),
        color_hex=pal["accent2"],
        width=18,
    )

    badge = cfg.cta_badge or cfg.sub_badge
    if badge:
        _draw_pill_badge(
            canvas,
            badge,
            x=SHORT_W // 2 - 40,
            y=1395,
            bg_hex=pal["accent"],
            fg_hex="#0B0F19",
            font_size=36,
            center_x=True,
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("RGB").save(out_path, format="PNG", optimize=True)
    return out_path


def render_cpu_ab_set(
    slug: str,
    title: str,
    out_dir: Path,
    *,
    explicit_hook: str = "",
    also_short_cover: bool = True,
    cta_badge: str = "",
) -> dict[str, Path]:
    """Render 3 distinct high-CTR A/B long-form thumbnails + 1 vertical Shorts cover on 100% CPU."""
    metaphor, expr = infer_metaphor_and_expression(f"{slug} {title}")
    hook_a = derive_hook_words(title, explicit_hook=explicit_hook, max_words=3)

    base_layout = _stable_index(slug, "layout", len(LAYOUT_MODES))
    base_pal = _stable_index(slug, "palette", len(PALETTES))

    variants = [
        ("A", hook_a, LAYOUT_MODES[base_layout % len(LAYOUT_MODES)], base_pal % len(PALETTES), "PSYCHOLOGY"),
        ("B", "NOT YOUR FAULT", LAYOUT_MODES[(base_layout + 1) % len(LAYOUT_MODES)], (base_pal + 2) % len(PALETTES), "THE REAL REASON"),
        ("C", "BRAIN GLITCH?", LAYOUT_MODES[(base_layout + 2) % len(LAYOUT_MODES)], (base_pal + 4) % len(PALETTES), "WATCH THIS"),
    ]

    result: dict[str, Path] = {}
    for label, hook, layout, pal_idx, sub in variants:
        cfg = CpuThumbConfig(
            slug=slug,
            hook=hook,
            sub_badge=sub,
            layout=layout,
            palette_idx=pal_idx,
            expression=expr,
            metaphor=metaphor,
        )
        out_p = out_dir / f"{slug}_thumb_{label}.png"
        render_long_thumbnail(cfg, out_p)
        result[f"thumb_{label}"] = out_p

    if also_short_cover:
        short_cfg = CpuThumbConfig(
            slug=slug,
            hook=hook_a,
            sub_badge="THE CURIOSITY CATALOGUE",
            layout="left_hook_arrow",
            palette_idx=base_pal % len(PALETTES),
            expression=expr,
            metaphor=metaphor,
            cta_badge=cta_badge or "60 SEC PSYCHOLOGY",
        )
        short_p = out_dir / f"{slug}_short_cover.png"
        render_short_cover(short_cfg, short_p)
        result["short_cover"] = short_p

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="100% CPU High-CTR Thumbnail Engine (Long 1280x720 + Shorts 1080x1920).")
    parser.add_argument("--slug", required=True)
    parser.add_argument("--title", default="")
    parser.add_argument("--hook", default="")
    parser.add_argument("--out-dir", type=Path, default=BASE_DIR / "output")
    parser.add_argument("--short-only", action="store_true")
    parser.add_argument("--cta-badge", default="")
    args = parser.parse_args()

    title = args.title
    if not title:
        meta_p = BASE_DIR / "projects" / args.slug / "metadata.json"
        if meta_p.exists():
            try:
                title = str(json.loads(meta_p.read_text(encoding="utf-8")).get("title") or "")
            except Exception:
                pass
    if not title:
        title = args.slug.replace("-", " ").title()

    if args.short_only:
        metaphor, expr = infer_metaphor_and_expression(f"{args.slug} {title}")
        cfg = CpuThumbConfig(
            slug=args.slug,
            hook=derive_hook_words(title, explicit_hook=args.hook, max_words=3),
            palette_idx=_stable_index(args.slug, "palette", len(PALETTES)),
            expression=expr,
            metaphor=metaphor,
            cta_badge=args.cta_badge or "60 SEC PSYCHOLOGY",
        )
        out_p = args.out_dir / f"{args.slug}_short_cover.png"
        render_short_cover(cfg, out_p)
        print(f"Rendered Shorts cover: {out_p}", flush=True)
    else:
        written = render_cpu_ab_set(
            args.slug,
            title,
            args.out_dir,
            explicit_hook=args.hook,
            also_short_cover=True,
            cta_badge=args.cta_badge,
        )
        for k, p in written.items():
            print(f"Rendered {k}: {p}", flush=True)


if __name__ == "__main__":
    main()
