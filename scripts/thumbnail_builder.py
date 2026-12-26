#!/usr/bin/env python3
"""Ink Explainer-style YouTube thumbnail generator (100% CPU High-CTR engine + optional FLUX comic background).

Generates full-bleed, high-CTR 1280x720 long-form A/B thumbnails and 1080x1920 Shorts covers
on 100% CPU via cpu_thumbnails.py (4 rotating compositions), or optionally composites Pillow
hook text over Cloudflare Workers AI (@cf/black-forest-labs/flux-1-schnell) scenes.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import sys
from typing import Any

try:
    import cairosvg
except ImportError:
    cairosvg = None  # type: ignore[assignment]
from PIL import Image, ImageDraw, ImageFilter, ImageFont

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import generate_frames as gf  # noqa: E402
import hand_drawn as hd  # noqa: E402
import cpu_thumbnails as ct  # noqa: E402

BASE_DIR = SCRIPT_DIR.parent
DEFAULT_OUTPUT_DIR = BASE_DIR / "output"
THUMB_WIDTH = 1280
THUMB_HEIGHT = 720
MAX_HEADLINE_WORDS = 4

YELLOW_HOOK = "#FFE600"
WHITE_HOOK = "#FFFFFF"
OUTLINE_BLACK = (10, 12, 16, 255)

THUMBNAIL_STYLE_PREFIX = (
    "full-bleed 2D hand-drawn Ink Explainer style YouTube cartoon illustration, crisp black ink outlines, "
    "expressive white round-head stickman protagonist with messy brown hair and casual hoodie/tunic large in the foreground "
    "showing huge exaggerated emotion, rich colorful cel-shaded storybook environment behind them with dramatic lighting, "
    "sky, weather, and tiny background details, clean open sky space across the top for bold title text"
)
THUMBNAIL_NO_TEXT_SUFFIX = (
    "no dark blue gradient, no empty void background, no 3D rendering, no photorealism, "
    "absolutely zero text, no words, no letters, no numbers, no logos, no labels, "
    "no speech bubbles with text, no captions, no watermark, no signature"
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


@dataclass(frozen=True)
class ThumbnailSpec:
    label: str
    headline: str
    scene_prompt: str
    headline_color: str = YELLOW_HOOK
    env_theme: str = "office"
    expression: str = "shocked"
    metaphor: str = "brain"
    persona: str = "narrator"


def validate_headline_word_count(headline: str, max_words: int = MAX_HEADLINE_WORDS) -> str:
    """Enforce the 0-4 word maximum for punchy, mobile-readable Ink Explainer thumbnails."""
    cleaned = " ".join(headline.strip().split())
    words = cleaned.split() if cleaned else []
    if len(words) > max_words:
        raise ValueError(f"Thumbnail headline must be 0-{max_words} words, got {len(words)}: {headline!r}")
    return cleaned


def build_thumbnail_ai_prompt(scene_prompt: str) -> str:
    """Build a zero-text, bright full-bleed 2D comic prompt for FLUX-1-schnell."""
    cleaned = scene_prompt.strip().strip(",")
    parts = [THUMBNAIL_STYLE_PREFIX]
    if cleaned:
        parts.append(cleaned)
    parts.append(THUMBNAIL_NO_TEXT_SUFFIX)
    return ", ".join(parts)


def load_chunky_font(font_size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for font_path in CANDIDATE_BOLD_FONTS:
        if Path(font_path).exists():
            try:
                return ImageFont.truetype(font_path, font_size)
            except OSError:
                continue
    return ImageFont.load_default()


def _hex_to_rgba(color: str, alpha: int = 255) -> tuple[int, int, int, int]:
    cleaned = color.strip().lstrip("#")
    if len(cleaned) == 3:
        cleaned = "".join(c * 2 for c in cleaned)
    if len(cleaned) != 6:
        raise ValueError(f"Invalid hex color: {color!r}")
    return (int(cleaned[0:2], 16), int(cleaned[2:4], 16), int(cleaned[4:6], 16), alpha)


def _fit_font_for_width(
    text: str,
    max_width: int,
    start_size: int = 152,
    min_size: int = 60,
) -> tuple[ImageFont.FreeTypeFont | ImageFont.ImageFont, int, int, int]:
    probe = ImageDraw.Draw(Image.new("RGBA", (THUMB_WIDTH, 280), (0, 0, 0, 0)))
    for size in range(start_size, min_size - 1, -4):
        font = load_chunky_font(size)
        stroke_w = max(10, int(round(size * 0.11)))
        bbox = probe.textbbox((0, 0), text, font=font, stroke_width=stroke_w)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        if tw <= max_width:
            return font, size, stroke_w, th
    font = load_chunky_font(min_size)
    stroke_w = max(8, int(round(min_size * 0.11)))
    bbox = probe.textbbox((0, 0), text, font=font, stroke_width=stroke_w)
    return font, min_size, stroke_w, bbox[3] - bbox[1]


def composite_hook_text(
    background: Image.Image,
    headline: str,
    *,
    text_color: str = YELLOW_HOOK,
    top_margin: int = 34,
    max_width_ratio: float = 0.90,
) -> Image.Image:
    cleaned = validate_headline_word_count(headline).upper()
    canvas = background.convert("RGBA")
    if canvas.size != (THUMB_WIDTH, THUMB_HEIGHT):
        canvas = canvas.resize((THUMB_WIDTH, THUMB_HEIGHT), Image.Resampling.LANCZOS)

    if not cleaned:
        return canvas.convert("RGB")

    max_w = int(THUMB_WIDTH * max_width_ratio)
    font, font_size, stroke_w, _text_h = _fit_font_for_width(cleaned, max_w)
    fill_rgba = _hex_to_rgba(text_color, 255)

    draw_probe = ImageDraw.Draw(canvas)
    bbox = draw_probe.textbbox((0, 0), cleaned, font=font, stroke_width=stroke_w)
    text_w = bbox[2] - bbox[0]
    x = int((THUMB_WIDTH - text_w) / 2 - bbox[0])
    y = int(top_margin - bbox[1])

    shadow_layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    shadow_draw = ImageDraw.Draw(shadow_layer)
    shadow_offset_y = max(6, int(round(font_size * 0.065)))
    shadow_offset_x = max(3, int(round(font_size * 0.03)))
    shadow_draw.text(
        (x + shadow_offset_x, y + shadow_offset_y),
        cleaned,
        font=font,
        fill=(0, 0, 0, 215),
        stroke_width=stroke_w + 2,
        stroke_fill=(0, 0, 0, 215),
    )
    shadow_layer = shadow_layer.filter(ImageFilter.GaussianBlur(radius=7))
    canvas = Image.alpha_composite(canvas, shadow_layer)

    text_layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    text_draw = ImageDraw.Draw(text_layer)
    text_draw.text(
        (x, y),
        cleaned,
        font=font,
        fill=fill_rgba,
        stroke_width=stroke_w,
        stroke_fill=OUTLINE_BLACK,
    )
    canvas = Image.alpha_composite(canvas, text_layer)
    return canvas.convert("RGB")


def _theme_backdrop_svg(theme: str, seed: str) -> str:
    t = theme.strip().lower()
    if t == "savannah":
        return (
            f'<rect x="0" y="0" width="{THUMB_WIDTH}" height="430" fill="#7CE0FF"/>'
            '<circle cx="1070" cy="145" r="78" fill="#FFE047" stroke="#16181D" stroke-width="6"/>'
            '<ellipse cx="260" cy="160" rx="115" ry="42" fill="#FFFFFF" stroke="#16181D" stroke-width="5"/>'
            '<ellipse cx="330" cy="140" rx="75" ry="38" fill="#FFFFFF" stroke="#16181D" stroke-width="5"/>'
            f'<path d="M 0 430 Q 320 385 680 420 T {THUMB_WIDTH} 395 L {THUMB_WIDTH} {THUMB_HEIGHT} L 0 {THUMB_HEIGHT} Z" '
            'fill="#F2C14E" stroke="#16181D" stroke-width="6"/>'
            '<path d="M 0 515 Q 420 470 860 515 T 1280 495 L 1280 720 L 0 720 Z" '
            'fill="#D99B26" stroke="#16181D" stroke-width="5"/>'
            '<rect x="1030" y="255" width="30" height="175" fill="#7D4E24" stroke="#16181D" stroke-width="5"/>'
            '<ellipse cx="1045" cy="250" rx="135" ry="46" fill="#5CB85C" stroke="#16181D" stroke-width="6"/>'
            '<rect x="130" y="345" width="18" height="90" fill="#7D4E24" stroke="#16181D" stroke-width="4"/>'
            '<ellipse cx="139" cy="340" rx="72" ry="26" fill="#68C868" stroke="#16181D" stroke-width="5"/>'
        )
    if t == "street":
        return (
            f'<rect x="0" y="0" width="{THUMB_WIDTH}" height="465" fill="#89DCFF"/>'
            '<ellipse cx="220" cy="135" rx="95" ry="36" fill="#FFFFFF" stroke="#16181D" stroke-width="5"/>'
            '<ellipse cx="1040" cy="150" rx="110" ry="38" fill="#FFFFFF" stroke="#16181D" stroke-width="5"/>'
            '<rect x="0" y="250" width="185" height="230" fill="#FF9E6D" stroke="#16181D" stroke-width="6"/>'
            '<rect x="180" y="195" width="175" height="285" fill="#FFD166" stroke="#16181D" stroke-width="6"/>'
            '<rect x="930" y="220" width="170" height="260" fill="#9AE6B4" stroke="#16181D" stroke-width="6"/>'
            '<rect x="1095" y="180" width="185" height="300" fill="#FFA8C5" stroke="#16181D" stroke-width="6"/>'
            '<rect x="215" y="235" width="44" height="58" fill="#D9F4FF" stroke="#16181D" stroke-width="4"/>'
            '<rect x="280" y="235" width="44" height="58" fill="#D9F4FF" stroke="#16181D" stroke-width="4"/>'
            '<rect x="965" y="260" width="44" height="58" fill="#D9F4FF" stroke="#16181D" stroke-width="4"/>'
            '<rect x="1028" y="260" width="44" height="58" fill="#D9F4FF" stroke="#16181D" stroke-width="4"/>'
            f'<rect x="0" y="470" width="{THUMB_WIDTH}" height="95" fill="#E8E4DA" stroke="#16181D" stroke-width="6"/>'
            f'<rect x="0" y="560" width="{THUMB_WIDTH}" height="160" fill="#636E7A" stroke="#16181D" stroke-width="6"/>'
            '<rect x="120" y="630" width="140" height="16" fill="#FFE600"/>'
            '<rect x="420" y="630" width="140" height="16" fill="#FFE600"/>'
            '<rect x="720" y="630" width="140" height="16" fill="#FFE600"/>'
            '<rect x="1020" y="630" width="140" height="16" fill="#FFE600"/>'
        )
    if t == "brain_room":
        return (
            f'<rect x="0" y="0" width="{THUMB_WIDTH}" height="500" fill="#FFEBC2"/>'
            f'<rect x="0" y="500" width="{THUMB_WIDTH}" height="220" fill="#8CD4B0" stroke="#16181D" stroke-width="6"/>'
            '<rect x="120" y="185" width="240" height="185" rx="14" fill="#9EE6FF" stroke="#16181D" stroke-width="6"/>'
            '<line x1="240" y1="185" x2="240" y2="370" stroke="#16181D" stroke-width="6"/>'
            '<line x1="120" y1="278" x2="360" y2="278" stroke="#16181D" stroke-width="6"/>'
            '<rect x="920" y="210" width="235" height="290" fill="#F4A261" stroke="#16181D" stroke-width="6"/>'
            '<rect x="945" y="245" width="185" height="45" fill="#FFE66D" stroke="#16181D" stroke-width="4"/>'
            '<rect x="945" y="315" width="185" height="45" fill="#9BF6FF" stroke="#16181D" stroke-width="4"/>'
            '<rect x="945" y="385" width="185" height="45" fill="#FFADAD" stroke="#16181D" stroke-width="4"/>'
            '<path d="M 45 565 L 45 450 L 310 450 L 310 565" fill="#E09F63" stroke="#16181D" stroke-width="6"/>'
        )
    return (
        f'<rect x="0" y="0" width="{THUMB_WIDTH}" height="495" fill="#FFF3D1"/>'
        f'<rect x="0" y="495" width="{THUMB_WIDTH}" height="225" fill="#B6E3A8" stroke="#16181D" stroke-width="6"/>'
        '<rect x="85" y="190" width="280" height="190" fill="#8FE1FF" stroke="#16181D" stroke-width="6"/>'
        '<circle cx="155" cy="245" r="28" fill="#FFE047" stroke="#16181D" stroke-width="4"/>'
        '<ellipse cx="290" cy="255" rx="48" ry="20" fill="#FFFFFF" stroke="#16181D" stroke-width="4"/>'
        '<rect x="905" y="205" width="290" height="205" rx="8" fill="#FFFFFF" stroke="#16181D" stroke-width="6"/>'
        '<polyline points="935,365 1000,320 1065,335 1155,245" fill="none" stroke="#EF476F" stroke-width="9" stroke-linecap="round"/>'
        '<rect x="85" y="445" width="335" height="165" fill="#E3A869" stroke="#16181D" stroke-width="6"/>'
        '<rect x="190" y="375" width="120" height="72" rx="6" fill="#5DADE2" stroke="#16181D" stroke-width="5"/>'
        '<rect x="980" y="455" width="70" height="105" fill="#D98A54" stroke="#16181D" stroke-width="5"/>'
        '<ellipse cx="1015" cy="430" rx="42" ry="52" fill="#4CAF50" stroke="#16181D" stroke-width="5"/>'
    )


def _ink_explainer_story_scene_svg(spec: ThumbnailSpec) -> str:
    """Rich full-bleed Ink Explainer 2D cartoon storybook scene (no flat voids, no clipart clutter)."""
    theme = spec.env_theme
    if theme == "night_bedroom":
        bg = (
            '<defs>'
            '<linearGradient id="sky" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#0d1b33"/><stop offset="100%" stop-color="#1b3054"/></linearGradient>'
            '<radialGradient id="glow" cx="78%" cy="62%" r="36%"><stop offset="0%" stop-color="#ff6b6b" stop-opacity="0.32"/><stop offset="100%" stop-color="#ff6b6b" stop-opacity="0"/></radialGradient>'
            '</defs>'
            '<rect width="1280" height="720" fill="url(#sky)"/>'
            '<rect x="0" y="545" width="1280" height="175" fill="#131c2e"/>'
            '<line x1="0" y1="545" x2="1280" y2="545" stroke="#090d16" stroke-width="6"/>'
            # Night window with moon & rain streaks
            '<rect x="850" y="165" width="320" height="230" rx="10" fill="#102447" stroke="#0b0f19" stroke-width="8"/>'
            '<circle cx="1075" cy="240" r="34" fill="#ffe66d"/>'
            '<circle cx="1090" cy="232" r="28" fill="#102447"/>'
            '<line x1="1010" y1="165" x2="1010" y2="395" stroke="#0b0f19" stroke-width="6"/>'
            '<line x1="850" y1="280" x2="1170" y2="280" stroke="#0b0f19" stroke-width="6"/>'
            # Bed + glowing 2:14 AM alarm clock
            '<rect x="115" y="420" width="540" height="230" rx="18" fill="#5c3a21" stroke="#0b0f19" stroke-width="7"/>'
            '<rect x="140" y="460" width="490" height="210" rx="16" fill="#2c5f8a" stroke="#0b0f19" stroke-width="7"/>'
            '<rect x="195" y="438" width="245" height="92" rx="22" fill="#e8eef5" stroke="#0b0f19" stroke-width="6"/>'
            '<rect x="745" y="470" width="215" height="190" rx="10" fill="#6b4426" stroke="#0b0f19" stroke-width="7"/>'
            '<rect x="780" y="410" width="145" height="62" rx="10" fill="#111622" stroke="#0b0f19" stroke-width="6"/>'
            '<text x="852" y="451" text-anchor="middle" font-family="DejaVu Sans Mono,monospace" font-weight="900" font-size="30" fill="#ff4d5a">2:14 AM</text>'
            '<rect width="1280" height="720" fill="url(#glow)"/>'
        )
        cx, gy, sc = 325.0, 740.0, 1.85
    elif theme == "savannah":
        bg = (
            '<defs>'
            '<linearGradient id="sky" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#5ec4f8"/><stop offset="68%" stop-color="#bce8ff"/><stop offset="100%" stop-color="#fff4c4"/></linearGradient>'
            '</defs>'
            '<rect width="1280" height="720" fill="url(#sky)"/>'
            '<circle cx="960" cy="275" r="56" fill="#ffe65c" stroke="#16181d" stroke-width="5"/>'
            '<g fill="#ffffff" opacity="0.92">'
            '<ellipse cx="220" cy="180" rx="95" ry="38"/><ellipse cx="290" cy="175" rx="70" ry="30"/>'
            '<ellipse cx="1080" cy="195" rx="85" ry="34"/>'
            '</g>'
            '<path d="M0,455 Q340,395 660,445 T1280,430 L1280,720 L0,720 Z" fill="#8cc665" stroke="#16181d" stroke-width="6"/>'
            '<path d="M0,535 Q420,475 840,540 T1280,520 L1280,720 L0,720 Z" fill="#69a84f" stroke="#16181d" stroke-width="6"/>'
            # Distant campfire & tiny silhouette figures (classic Ink Explainer depth!)
            '<polygon points="820,515 840,468 860,515" fill="#ff7b29" stroke="#16181d" stroke-width="4"/>'
            '<polygon points="828,515 840,485 852,515" fill="#ffe65c"/>'
            '<circle cx="775" cy="482" r="14" fill="#ffffff" stroke="#16181d" stroke-width="3.5"/>'
            '<line x1="775" y1="496" x2="775" y2="528" stroke="#16181d" stroke-width="4"/>'
            '<circle cx="905" cy="482" r="14" fill="#ffffff" stroke="#16181d" stroke-width="3.5"/>'
            '<line x1="905" y1="496" x2="905" y2="528" stroke="#16181d" stroke-width="4"/>'
            # Large foreground boulder
            '<path d="M40,720 Q80,390 290,415 Q430,445 450,720 Z" fill="#9ea8b3" stroke="#16181d" stroke-width="7"/>'
        )
        cx, gy, sc = 340.0, 770.0, 1.90
    elif theme == "rainy_cave":
        bg = (
            '<defs>'
            '<linearGradient id="sky" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#4e5d6c"/><stop offset="100%" stop-color="#7c8c9c"/></linearGradient>'
            '<radialGradient id="fire" cx="72%" cy="68%" r="42%"><stop offset="0%" stop-color="#ffaa33" stop-opacity="0.72"/><stop offset="100%" stop-color="#ffaa33" stop-opacity="0"/></radialGradient>'
            '</defs>'
            '<rect width="1280" height="720" fill="url(#sky)"/>'
            '<path d="M0,560 L1280,560 L1280,720 L0,720 Z" fill="#4f5c4a" stroke="#16181d" stroke-width="6"/>'
            # Cozy cave arch on right
            '<path d="M460,720 Q495,250 885,235 Q1230,245 1280,580 L1280,720 Z" fill="#5e5248" stroke="#16181d" stroke-width="8"/>'
            '<path d="M565,720 Q600,330 885,325 Q1135,335 1170,720 Z" fill="#2d231d" stroke="#16181d" stroke-width="6"/>'
            '<rect width="1280" height="720" fill="url(#fire)"/>'
            '<polygon points="835,645 875,540 915,645" fill="#ff6b1a" stroke="#16181d" stroke-width="5"/>'
            '<polygon points="852,645 875,580 898,645" fill="#ffe65c"/>'
            # Rain streaks on left
            '<g stroke="#dce8f5" stroke-width="3" opacity="0.55">'
            '<line x1="90" y1="140" x2="45" y2="270"/><line x1="190" y1="120" x2="145" y2="250"/>'
            '<line x1="300" y1="160" x2="255" y2="290"/><line x1="140" y1="310" x2="95" y2="440"/>'
            '<line x1="250" y1="340" x2="205" y2="470"/><line x1="370" y1="260" x2="325" y2="390"/>'
            '</g>'
        )
        cx, gy, sc = 435.0, 775.0, 1.85
    else:
        # Bright vibrant Ink Explainer comic street/hallway with depth
        bg = (
            '<defs>'
            '<linearGradient id="sky" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#58b9f5"/><stop offset="70%" stop-color="#c9edff"/><stop offset="100%" stop-color="#f5f0e1"/></linearGradient>'
            '</defs>'
            '<rect width="1280" height="720" fill="url(#sky)"/>'
            '<g fill="#ffffff" opacity="0.92">'
            '<ellipse cx="250" cy="195" rx="95" ry="36"/><ellipse cx="1010" cy="185" rx="105" ry="40"/>'
            '</g>'
            '<rect x="0" y="510" width="1280" height="210" fill="#d9ccb4" stroke="#16181d" stroke-width="6"/>'
            # Comic city buildings / school lockers in background
            '<rect x="650" y="255" width="175" height="260" rx="6" fill="#e8b86d" stroke="#16181d" stroke-width="6"/>'
            '<rect x="850" y="215" width="190" height="300" rx="6" fill="#88b7d5" stroke="#16181d" stroke-width="6"/>'
            '<rect x="1065" y="275" width="160" height="240" rx="6" fill="#d9897c" stroke="#16181d" stroke-width="6"/>'
            '<g fill="#fff8d6" stroke="#16181d" stroke-width="4">'
            '<rect x="685" y="295" width="42" height="52"/><rect x="750" y="295" width="42" height="52"/>'
            '<rect x="890" y="260" width="44" height="55"/><rect x="960" y="260" width="44" height="55"/>'
            '</g>'
        )
        cx, gy, sc = 365.0, 780.0, 1.92

    # Expressive Ink Explainer foreground stickman with messy hair + hoodie
    head_cy = gy - 235 * sc
    head_r = 46 * sc
    hair = (
        f'<path d="M{cx - head_r*0.92:.1f},{head_cy - head_r*0.25:.1f} '
        f'Q{cx - head_r*1.12:.1f},{head_cy - head_r*0.95:.1f} {cx - head_r*0.35:.1f},{head_cy - head_r*1.05:.1f} '
        f'L{cx - head_r*0.18:.1f},{head_cy - head_r*1.28:.1f} '
        f'L{cx + head_r*0.12:.1f},{head_cy - head_r*1.06:.1f} '
        f'L{cx + head_r*0.42:.1f},{head_cy - head_r*1.22:.1f} '
        f'Q{cx + head_r*1.08:.1f},{head_cy - head_r*0.85:.1f} {cx + head_r*0.92:.1f},{head_cy - head_r*0.20:.1f} '
        f'Q{cx + head_r*0.35:.1f},{head_cy - head_r*0.58:.1f} {cx - head_r*0.10:.1f},{head_cy - head_r*0.46:.1f} '
        f'Q{cx - head_r*0.55:.1f},{head_cy - head_r*0.62:.1f} {cx - head_r*0.92:.1f},{head_cy - head_r*0.25:.1f} Z" '
        f'fill="#6b4423" stroke="#16181d" stroke-width="5.5" stroke-linejoin="round"/>'
    )
    hoodie = (
        f'<path d="M{cx - 48*sc:.1f},{gy - 182*sc:.1f} L{cx + 48*sc:.1f},{gy - 182*sc:.1f} '
        f'L{cx + 60*sc:.1f},{gy - 40*sc:.1f} L{cx - 60*sc:.1f},{gy - 40*sc:.1f} Z" '
        f'fill="#2f6fb8" stroke="#16181d" stroke-width="7" stroke-linejoin="round"/>'
    )
    stickman = hd.draw_stickman_svg(
        cx=cx,
        ground_y=gy,
        scale=sc,
        expression=spec.expression,
        persona=spec.persona,
        pupil_dx=6.0,
        pupil_dy=-1.0,
        seed=f"ink_{spec.label}",
        stroke_color="#16181D",
        head_fill="#FFFFFF",
        arms_mode="hold_head" if spec.expression in {"stressed", "crying", "shocked"} else "default",
    )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{THUMB_WIDTH}" height="{THUMB_HEIGHT}" '
        f'viewBox="0 0 {THUMB_WIDTH} {THUMB_HEIGHT}">\n'
        f'  {bg}\n  {hoodie}\n  {stickman}\n  {hair}\n'
        f'</svg>'
    )


def build_bright_comic_fallback_svg(spec: ThumbnailSpec, seed_prefix: str = "thumb") -> str:
    return _ink_explainer_story_scene_svg(spec)


def _generate_fallback_background(spec: ThumbnailSpec, seed_prefix: str) -> Image.Image:
    import shutil
    import subprocess
    from io import BytesIO

    svg_text = build_bright_comic_fallback_svg(spec, seed_prefix=seed_prefix)
    resvg_bin = shutil.which("resvg") or shutil.which("rsvg-convert")
    if resvg_bin:
        tmp_svg = Path(f"/tmp/{seed_prefix}_{spec.label}.svg")
        tmp_png = Path(f"/tmp/{seed_prefix}_{spec.label}.png")
        tmp_svg.write_text(svg_text, encoding="utf-8")
        if resvg_bin.endswith("resvg"):
            subprocess.run([resvg_bin, "-w", str(THUMB_WIDTH), "-h", str(THUMB_HEIGHT), str(tmp_svg), str(tmp_png)], check=True)
        else:
            subprocess.run([resvg_bin, "-w", str(THUMB_WIDTH), "-h", str(THUMB_HEIGHT), str(tmp_svg), "-o", str(tmp_png)], check=True)
        with Image.open(tmp_png) as im:
            return im.convert("RGB")
    if cairosvg is not None:
        png_bytes = cairosvg.svg2png(
            bytestring=svg_text.encode("utf-8"),
            output_width=THUMB_WIDTH,
            output_height=THUMB_HEIGHT,
        )
        with Image.open(BytesIO(png_bytes)) as img:
            return img.convert("RGB")
    tmp = Path(f"/tmp/{seed_prefix}_{spec.label}.png")
    cfg = ct.CpuThumbConfig(slug=seed_prefix, hook="", layout="comic_burst", expression=spec.expression, metaphor=spec.metaphor)
    ct.render_long_thumbnail(cfg, tmp)
    with Image.open(tmp) as im:
        return im.convert("RGB")


def generate_thumbnail_background(
    spec: ThumbnailSpec,
    dest_path: Path,
    *,
    provider_name: str = "auto",
    seed: int = 42,
    timeout_sec: float = 30.0,
    max_retries: int = 2,
    force: bool = False,
    allow_fallback: bool = True,
    opener: Any = None,
    sleep_fn: Any = None,
) -> tuple[Image.Image, str]:
    if dest_path.exists() and dest_path.stat().st_size > 0 and not force:
        with Image.open(dest_path) as existing:
            return existing.convert("RGB"), "cached_bg"

    provider = gf.resolve_image_provider(provider_name)
    full_prompt = build_thumbnail_ai_prompt(spec.scene_prompt)

    if not provider.get("authenticated") and allow_fallback and provider["name"] != "cloudflare":
        img = _generate_fallback_background(spec, seed_prefix=dest_path.stem)
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        img.save(dest_path, format="PNG")
        return img, "bright_svg_fallback"

    req_obj, redacted_url = gf.build_image_request(
        full_prompt,
        provider=provider,
        width=THUMB_WIDTH,
        height=THUMB_HEIGHT,
        seed=seed,
    )
    kwargs: dict[str, Any] = {
        "width": THUMB_WIDTH,
        "height": THUMB_HEIGHT,
        "max_retries": max_retries,
        "timeout_sec": timeout_sec,
        "opener": opener,
        "request_obj": req_obj,
        "provider_name": provider["name"],
    }
    if sleep_fn is not None:
        kwargs["sleep_fn"] = sleep_fn

    try:
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        gf.download_frame_with_retry(redacted_url, dest_path, **kwargs)
        with Image.open(dest_path) as generated:
            return generated.convert("RGB"), f"ai_{provider['name']}"
    except Exception as exc:
        err_text = str(exc)
        is_http_4xx_5xx = any(
            token in err_text
            for token in ("HTTP Error 400", "HTTP Error 500", "HTTP Error 502", "HTTP Error 503", "HTTP Error 504")
        )
        if not allow_fallback and not is_http_4xx_5xx:
            raise
        if not allow_fallback and is_http_4xx_5xx:
            print(
                f"Warning: AI thumbnail background '{dest_path.name}' hit {err_text}; "
                "falling back to local Pillow/SVG background.",
                file=sys.stderr,
                flush=True,
            )
        print(
            f"Warning: thumbnail AI background failed ({exc}); using bright comic SVG fallback for {dest_path.name}.",
            file=sys.stderr,
            flush=True,
        )
        img = _generate_fallback_background(spec, seed_prefix=dest_path.stem)
        img.save(dest_path, format="PNG")
        return img, "bright_svg_fallback"


PROJECT_THUMB_PRESETS: dict[str, list[ThumbnailSpec]] = {
    "why-you-sound-smarter-in-your-head": [
        ThumbnailSpec(
            label="A",
            headline="BRAIN = MOUTH?",
            scene_prompt="bright sunny office meeting room with chalkboard and potted plants, panicked round-head stickman",
            headline_color=YELLOW_HOOK,
            env_theme="office",
            expression="stressed",
            metaphor="brain",
        ),
        ThumbnailSpec(
            label="B",
            headline="TOO SMART?",
            scene_prompt="colorful bright pastel library room with warm sunlit windows and tall bookshelves",
            headline_color=WHITE_HOOK,
            env_theme="brain_room",
            expression="shocked",
            metaphor="lock",
        ),
        ThumbnailSpec(
            label="C",
            headline="MIND BLANK",
            scene_prompt="bright lively city cafe interior with sunny windows and warm yellow walls",
            headline_color=YELLOW_HOOK,
            env_theme="street",
            expression="shocked",
            metaphor="clock",
        ),
    ],
}


def _short_hook_from_text(text: str, fallback: str = "WAIT WHAT?") -> str:
    stop = {"why", "you", "your", "the", "a", "an", "in", "on", "of", "to", "for", "at", "and", "or", "is", "are", "so"}
    words = [w.upper() for w in re.findall(r"[A-Za-z0-9]+", text) if w.lower() not in stop]
    if not words:
        return fallback
    chosen = words[:3]
    hook = " ".join(chosen)
    if not hook.endswith(("?", "!")) and len(chosen) <= 3:
        hook += "?"
    return validate_headline_word_count(hook)


def default_specs_for_slug(slug: str, base_dir: Path = BASE_DIR) -> list[ThumbnailSpec]:
    if slug in PROJECT_THUMB_PRESETS:
        return PROJECT_THUMB_PRESETS[slug]

    meta_path = base_dir / "projects" / slug / "metadata.json"
    title = slug.replace("-", " ").title()
    hook_a = ""
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            title = str(meta.get("title") or title)
            ab = meta.get("ab_variants") or []
            if isinstance(ab, list) and ab and isinstance(ab[0], dict):
                raw_h = str(ab[0].get("headline") or "").strip()
                if raw_h and len(raw_h.split()) <= MAX_HEADLINE_WORDS:
                    hook_a = raw_h.upper()
        except (OSError, json.JSONDecodeError):
            pass

    if not hook_a:
        hook_a = _short_hook_from_text(title, "WAIT WHAT?")
    topic_desc = title.lower()
    if any(k in topic_desc for k in ("cringe", "memor", "sleep", "night", "2 am", "3 am", "overthink", "bed")):
        theme_a, prompt_a = "night_bedroom", f"dark blue 2 AM bedroom with moonlit window and glowing red alarm clock, messy-hair stickman sitting up wide-eyed in bed reacting to {topic_desc}"
    elif any(k in topic_desc for k in ("ancient", "human", "evolution", "survival", "tribe", "cave")):
        theme_a, prompt_a = "savannah", f"bright sunny green hills with blue sky and distant campfire, messy-hair cartoon stickman leaning on rock reacting to {topic_desc}"
    elif any(k in topic_desc for k in ("rain", "sad", "cry", "burnout", "freeze", "tired", "stress")):
        theme_a, prompt_a = "rainy_cave", f"moody rainy gray outdoor scene with warm glowing campfire inside cozy shelter, exhausted messy-hair stickman reacting to {topic_desc}"
    else:
        theme_a, prompt_a = "street", f"vibrant sunlit cartoon street and colorful buildings under blue sky, expressive messy-hair stickman in foreground reacting to {topic_desc}"

    return [
        ThumbnailSpec(
            label="A",
            headline=hook_a,
            scene_prompt=prompt_a,
            headline_color=YELLOW_HOOK,
            env_theme=theme_a,
            expression="shocked",
            metaphor="brain",
        ),
        ThumbnailSpec(
            label="B",
            headline="NOT YOUR FAULT",
            scene_prompt=f"bright sunny green hills and blue sky with tiny campfire figures in distance, expressive messy-hair stickman reacting to {topic_desc}",
            headline_color=WHITE_HOOK,
            env_theme="savannah",
            expression="stressed",
            metaphor="clock",
        ),
        ThumbnailSpec(
            label="C",
            headline="BRAIN GLITCH?",
            scene_prompt=f"moody rainy outdoor scene with glowing warm campfire inside shelter, wide-eyed messy-hair stickman reacting to {topic_desc}",
            headline_color=YELLOW_HOOK,
            env_theme="rainy_cave",
            expression="shocked",
            metaphor="lock",
        ),
    ]


def render_thumbnails_for_slug(
    slug: str,
    specs: list[ThumbnailSpec] | None = None,
    base_dir: Path = BASE_DIR,
    output_dir: Path | None = None,
    project_dir: Path | None = None,
    *,
    provider_name: str = "auto",
    use_ai: bool = True,
    force_bg: bool = False,
    strict: bool = False,
    seed: int | None = None,
    opener: Any = None,
    sleep_fn: Any = None,
) -> list[Path]:
    out_dir = output_dir or (base_dir / "output")
    proj_dir = project_dir or (base_dir / "projects" / slug)
    out_dir.mkdir(parents=True, exist_ok=True)
    proj_dir.mkdir(parents=True, exist_ok=True)

    base_seed = gf.derive_project_seed(proj_dir) if seed is None else seed
    chosen = specs or default_specs_for_slug(slug, base_dir=base_dir)
    meta_path = proj_dir / "metadata.json"
    ep_title = slug.replace("-", " ").title()
    explicit_hook = chosen[0].headline if chosen else ""
    if meta_path.exists():
        try:
            _m = json.loads(meta_path.read_text(encoding="utf-8"))
            ep_title = str(_m.get("title") or ep_title)
            if _m.get("thumbnail_hook"):
                explicit_hook = str(_m["thumbnail_hook"]).strip()
        except (OSError, json.JSONDecodeError):
            pass

    has_ai_keys = bool(
        (os.environ.get("CLOUDFLARE_ACCOUNT_ID") and os.environ.get("CLOUDFLARE_API_TOKEN"))
        or os.environ.get("POLLINATIONS_API_KEY")
    )
    if (not use_ai) or (not has_ai_keys and not strict):
        written_cpu: list[Path] = []
        for spec in chosen:
            validate_headline_word_count(spec.headline)
            bg_img = _generate_fallback_background(spec, seed_prefix=slug)
            final_img = composite_hook_text(bg_img, spec.headline, text_color=spec.headline_color)
            png_path = out_dir / f"{slug}_thumb_{spec.label}.png"
            final_img.save(png_path, format="PNG")
            print(f"Rendered {png_path} (bg=ink_explainer_cpu_svg, headline={spec.headline!r})", flush=True)
            written_cpu.append(png_path)
        metaphor, expr = ct.infer_metaphor_and_expression(f"{slug} {ep_title}")
        short_cfg = ct.CpuThumbConfig(
            slug=slug,
            hook=ct.derive_hook_words(ep_title, explicit_hook=explicit_hook, max_words=3),
            palette_idx=ct._stable_index(slug, "palette", len(ct.PALETTES)),
            expression=expr,
            metaphor=metaphor,
            cta_badge="FULL VIDEO IN DESCRIPTION",
        )
        short_cover_p = ct.render_short_cover(short_cfg, out_dir / f"{slug}_short_cover.png")
        print(f"Rendered {short_cover_p} (bg=cpu_short_cover_1080x1920)", flush=True)
        return written_cpu

    written: list[Path] = []
    for idx, spec in enumerate(chosen):
        validate_headline_word_count(spec.headline)
        bg_path = proj_dir / f"thumb_bg_{spec.label}.png"
        png_path = out_dir / f"{slug}_thumb_{spec.label}.png"

        bg_img, bg_source = generate_thumbnail_background(
            spec,
            bg_path,
            provider_name=provider_name,
            seed=base_seed + idx,
            force=force_bg,
            allow_fallback=not strict,
            opener=opener,
            sleep_fn=sleep_fn,
        )
        final_img = composite_hook_text(
            bg_img,
            spec.headline,
            text_color=spec.headline_color,
        )
        final_img.save(png_path, format="PNG")
        print(f"Rendered {png_path} (bg={bg_source}, headline={spec.headline!r})", flush=True)
        written.append(png_path)

    metaphor, expr = ct.infer_metaphor_and_expression(f"{slug} {ep_title}")
    short_cfg = ct.CpuThumbConfig(
        slug=slug,
        hook=ct.derive_hook_words(ep_title, explicit_hook=explicit_hook, max_words=3),
        palette_idx=ct._stable_index(slug, "palette", len(ct.PALETTES)),
        expression=expr,
        metaphor=metaphor,
        cta_badge="FULL VIDEO IN DESCRIPTION",
    )
    short_cover_p = ct.render_short_cover(short_cfg, out_dir / f"{slug}_short_cover.png")
    print(f"Rendered {short_cover_p} (bg=cpu_short_cover_1080x1920)", flush=True)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render 3 High-CTR A/B thumbnails + 1080x1920 Shorts cover on CPU (with optional FLUX AI mode)."
    )
    parser.add_argument("--slug", required=True, help="Project slug inside projects/<slug>/")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--project-dir", type=Path)
    parser.add_argument("--provider", choices=["auto", "cloudflare", "pollinations"], default="auto")
    parser.add_argument("--no-ai", "--cpu-only", dest="no_ai", action="store_true", help="100% CPU high-CTR thumbnail engine (zero AI image API)")
    parser.add_argument("--force-bg", action="store_true", help="Regenerate cached thumb_bg_*.png files")
    parser.add_argument("--strict", action="store_true", help="Fail immediately if AI thumbnail background generation fails")
    parser.add_argument("--seed", type=int, default=None, help="Optional fixed seed for AI background generation")
    args = parser.parse_args()
    render_thumbnails_for_slug(
        args.slug,
        base_dir=BASE_DIR,
        output_dir=args.output_dir,
        project_dir=args.project_dir,
        provider_name=args.provider,
        use_ai=not args.no_ai,
        force_bg=args.force_bg,
        strict=args.strict,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()