#!/usr/bin/env python3
"""Ink Explainer-style YouTube thumbnail generator (FLUX comic background + Pillow hook text).

Generates full-bleed, bright, colorful 2D hand-drawn explainer comic scenes via
Cloudflare Workers AI (@cf/black-forest-labs/flux-1-schnell) with zero text in
the AI prompt, then composites huge bold uppercase hook text across the top
center using Pillow with a thick black outline and subtle drop shadow.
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

import cairosvg
from PIL import Image, ImageDraw, ImageFilter, ImageFont

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import generate_frames as gf  # noqa: E402
import hand_drawn as hd  # noqa: E402

BASE_DIR = SCRIPT_DIR.parent
DEFAULT_OUTPUT_DIR = BASE_DIR / "output"
THUMB_WIDTH = 1280
THUMB_HEIGHT = 720
MAX_HEADLINE_WORDS = 4

# Bright yellow (#FFE600) and crisp white (#FFFFFF) for high mobile CTR.
YELLOW_HOOK = "#FFE600"
WHITE_HOOK = "#FFFFFF"
OUTLINE_BLACK = (10, 12, 16, 255)

THUMBNAIL_STYLE_PREFIX = (
    "full-bleed 2D hand-drawn explainer comic illustration, bright vivid flat colors, "
    "clean thick black ink outlines, expressive round-head stickman characters in dramatic action, "
    "rich detailed colorful environment with sky or bright room walls and expressive props, "
    "energetic educational YouTube thumbnail composition, wide clean open space across the top center for headline overlay"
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
    env_theme: str = "office"  # "office" | "street" | "savannah" | "brain_room"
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
    """Load the boldest available sans-serif TTF font for chunky thumbnail hook text."""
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
    """Find the largest bold font size that fits text within max_width with thick stroke."""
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
    """Composite huge bold uppercase hook text across the top center with outline and drop shadow."""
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

    # Subtle soft drop shadow layer behind outlined text for instant pop on bright backgrounds.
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

    # Crisp main outlined uppercase headline.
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
    """Bright, colorful full-bleed comic backdrop (NO dark blue gradient, NO empty void)."""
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
    # Default: bright colorful office room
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


def build_bright_comic_fallback_svg(spec: ThumbnailSpec, seed_prefix: str = "thumb") -> str:
    """Render a bright, colorful full-bleed comic SVG fallback when AI generation is disabled/offline."""
    seed = f"{seed_prefix}_{spec.label}"
    parts: list[str] = [
        _theme_backdrop_svg(spec.env_theme, seed),
        # Subtle comic action burst behind central subject
        '<polygon points="640,220 690,340 820,300 735,410 845,485 705,495 660,625 585,505 445,520 535,410 435,315 575,345" '
        'fill="#FFF9B0" stroke="#16181D" stroke-width="4" opacity="0.85"/>',
        # Giant expressive prop/metaphor on the right-middle
        hd.draw_icon_svg(
            spec.metaphor,
            cx=870.0,
            cy=430.0,
            size=265.0,
            dark_bg=False,
            seed=f"{seed}_meta",
        ),
        # Expressive round-head stickman in foreground action pose
        hd.draw_stickman_svg(
            cx=435.0,
            ground_y=845.0,
            scale=1.55,
            expression=spec.expression,
            persona=spec.persona,
            pupil_dx=5.0,
            pupil_dy=-1.0,
            seed=f"{seed}_man",
            stroke_color="#16181D",
            head_fill="#FFFFFF",
            arms_mode="hold_head" if spec.expression in {"stressed", "crying", "shocked"} else "default",
        ),
    ]
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{THUMB_WIDTH}" height="{THUMB_HEIGHT}" '
        f'viewBox="0 0 {THUMB_WIDTH} {THUMB_HEIGHT}">\n  '
        + "\n  ".join(parts)
        + "\n</svg>"
    )


def _generate_fallback_background(spec: ThumbnailSpec, seed_prefix: str) -> Image.Image:
    svg_text = build_bright_comic_fallback_svg(spec, seed_prefix=seed_prefix)
    png_bytes = cairosvg.svg2png(
        bytestring=svg_text.encode("utf-8"),
        output_width=THUMB_WIDTH,
        output_height=THUMB_HEIGHT,
    )
    from io import BytesIO

    with Image.open(BytesIO(png_bytes)) as img:
        return img.convert("RGB")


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
    """Generate or load a bright zero-text 1280x720 comic background via Cloudflare FLUX."""
    if dest_path.exists() and dest_path.stat().st_size > 0 and not force:
        with Image.open(dest_path) as existing:
            return existing.convert("RGB"), "cached_bg"

    provider = gf.resolve_image_provider(provider_name)
    full_prompt = build_thumbnail_ai_prompt(spec.scene_prompt)

    # In offline/unauthenticated test environments, fall back cleanly to the bright comic SVG scene
    # unless caller explicitly asked for strict mode (allow_fallback=False).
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
            scene_prompt=(
                "bright sunny office meeting room with chalkboard and potted plants, "
                "one panicked round-head stickman sweating and grabbing his head while colorful tangled squiggles "
                "and glowing lightbulbs burst out of a giant comic brain above his head, tiny broken funnel leading to his open mouth, "
                "two surprised stickman coworkers watching across the table"
            ),
            headline_color=YELLOW_HOOK,
            env_theme="office",
            expression="stressed",
            metaphor="brain",
        ),
        ThumbnailSpec(
            label="B",
            headline="TOO SMART?",
            scene_prompt=(
                "colorful bright pastel library room with warm sunlit windows and tall bookshelves, "
                "confident expressive round-head stickman daydreaming of shiny golden trophies and rocket gears inside a huge thought cloud, "
                "contrasted with a tiny confused stickman scratching his head beside a jammed megaphone"
            ),
            headline_color=WHITE_HOOK,
            env_theme="brain_room",
            expression="shocked",
            metaphor="lock",
        ),
        ThumbnailSpec(
            label="C",
            headline="MIND BLANK",
            scene_prompt=(
                "bright lively city cafe interior with sunny windows and warm yellow walls, "
                "shocked round-head stickman frozen mid-sentence with wide eyes and sweat drops holding a microphone "
                "while tiny cartoon birds fly out of his open empty head vault, energetic comic action lines"
            ),
            headline_color=YELLOW_HOOK,
            env_theme="street",
            expression="shocked",
            metaphor="clock",
        ),
    ],
    "why-small-things-make-you-cry": [
        ThumbnailSpec(
            label="A",
            headline="WHY CRY?",
            scene_prompt=(
                "bright cozy sunlit kitchen room with pastel blue cabinets and tiled floor, "
                "dramatically shocked round-head stickman bursting into huge cartoon waterfall tears "
                "over a single tiny spilled orange coffee mug on the table, comical contrast"
            ),
            headline_color=YELLOW_HOOK,
            env_theme="office",
            expression="crying",
            metaphor="coffee",
        ),
        ThumbnailSpec(
            label="B",
            headline="99% FULL",
            scene_prompt=(
                "bright colorful backyard patio under sunny blue sky with clouds and green hedges, "
                "panicked round-head stickman staring at a gigantic overflowing bright red water bucket "
                "as one tiny blue droplet splashes on top and bursts the sides open"
            ),
            headline_color=WHITE_HOOK,
            env_theme="street",
            expression="shocked",
            metaphor="bucket",
        ),
        ThumbnailSpec(
            label="C",
            headline="LAST DROP",
            scene_prompt=(
                "bright playful science lab room with pastel green walls and sunlit windows, "
                "overwhelmed round-head stickman balancing an enormous stack of colorful comic boulders "
                "while a tiny feather lands on top and makes everything wobble wildly"
            ),
            headline_color=YELLOW_HOOK,
            env_theme="brain_room",
            expression="crying",
            metaphor="tear",
        ),
    ],
    "5-pm-brain-freeze": [
        ThumbnailSpec(
            label="A",
            headline="5:00 FREEZE",
            scene_prompt=(
                "bright colorful modern office room with large sunny window and yellow wall clock, "
                "wide-eyed panicked round-head stickman frozen like an ice cube at a cluttered desk "
                "covered with flying bright red envelopes and paper airplanes"
            ),
            headline_color=YELLOW_HOOK,
            env_theme="office",
            expression="stressed",
            metaphor="email",
        ),
        ThumbnailSpec(
            label="B",
            headline="BRAIN STUCK?",
            scene_prompt=(
                "vivid sunny pastel workspace room with bookshelves and potted plants, "
                "stressed round-head stickman pushing against a gigantic red alarm clock and padlock gears "
                "jammed inside an open head cutaway, comic motion lines"
            ),
            headline_color=WHITE_HOOK,
            env_theme="brain_room",
            expression="shocked",
            metaphor="clock",
        ),
        ThumbnailSpec(
            label="C",
            headline="99% RAM",
            scene_prompt=(
                "bright cheerful tech studio room with warm sunlit walls and colorful sticky notes everywhere, "
                "exhausted round-head stickman sweating behind a glowing overheating laptop billowing cartoon steam puffs "
                "and floating browser windows with blank shapes"
            ),
            headline_color=YELLOW_HOOK,
            env_theme="office",
            expression="stressed",
            metaphor="lock",
        ),
    ],
    "quietest-person-in-the-room": [
        ThumbnailSpec(
            label="A",
            headline="CALM WINS",
            scene_prompt=(
                "bright colorful sunlit conference room with big glass windows and plants, "
                "calm smiling round-head stickman sitting relaxed with arms crossed radiating a golden aura "
                "while four frantic stickmen around him panic and jump in the air waving papers"
            ),
            headline_color=YELLOW_HOOK,
            env_theme="office",
            expression="happy",
            metaphor="brain",
        ),
        ThumbnailSpec(
            label="B",
            headline="SAY LESS",
            scene_prompt=(
                "bright bustling city street under blue sky with colorful buildings and clouds, "
                "composed expressive round-head stickman holding up one quiet finger "
                "while huge shocked crowds of comic stickmen freeze and lean in to listen"
            ),
            headline_color=WHITE_HOOK,
            env_theme="street",
            expression="shocked",
            metaphor="clock",
        ),
        ThumbnailSpec(
            label="C",
            headline="NO PANIC",
            scene_prompt=(
                "bright sunny golden savannah plain with blue sky and acacia trees, "
                "calm confident round-head stickman standing completely still holding a steaming mug "
                "while a tiny startled cartoon lion peeks curiously from behind a rock"
            ),
            headline_color=YELLOW_HOOK,
            env_theme="savannah",
            expression="happy",
            metaphor="lock",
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
    """Return curated bright comic specs or synthesize 3 specs from metadata.json / slug."""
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
    return [
        ThumbnailSpec(
            label="A",
            headline=hook_a,
            scene_prompt=(
                f"bright sunny colorful comic office room with blue sky visible through big window, "
                f"dramatic shocked round-head stickman reacting to {topic_desc}, "
                "vivid expressive props, lightning bolts and motion lines"
            ),
            headline_color=YELLOW_HOOK,
            env_theme="office",
            expression="shocked",
            metaphor="brain",
        ),
        ThumbnailSpec(
            label="B",
            headline="NOT YOUR FAULT",
            scene_prompt=(
                f"bright golden savannah under sunny blue sky with clouds and green acacia trees, "
                f"expressive prehistoric round-head stickman and modern stickman side by side reacting to {topic_desc}, "
                "vivid educational comic action scene"
            ),
            headline_color=WHITE_HOOK,
            env_theme="savannah",
            expression="stressed",
            metaphor="clock",
        ),
        ThumbnailSpec(
            label="C",
            headline="BRAIN GLITCH?",
            scene_prompt=(
                f"bright lively city street under sunny blue sky with colorful buildings, "
                f"confused wide-eyed round-head stickman pointing at a giant glowing cartoon brain prop depicting {topic_desc}, "
                "fun energetic comic explosion lines"
            ),
            headline_color=YELLOW_HOOK,
            env_theme="street",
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
    written: list[Path] = []
    for idx, spec in enumerate(chosen):
        validate_headline_word_count(spec.headline)
        bg_path = proj_dir / f"thumb_bg_{spec.label}.png"
        png_path = out_dir / f"{slug}_thumb_{spec.label}.png"

        if use_ai:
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
        else:
            bg_img = _generate_fallback_background(spec, seed_prefix=f"{slug}_{spec.label}")
            bg_img.save(bg_path, format="PNG")
            bg_source = "bright_svg_no_ai"

        final_img = composite_hook_text(
            bg_img,
            spec.headline,
            text_color=spec.headline_color,
        )
        final_img.save(png_path, format="PNG")
        print(f"Rendered {png_path} (bg={bg_source}, headline={spec.headline!r})", flush=True)
        written.append(png_path)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render 3 Ink Explainer-style A/B thumbnails (FLUX comic scene + Pillow hook text)."
    )
    parser.add_argument("--slug", required=True, help="Project slug inside projects/<slug>/")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--project-dir", type=Path)
    parser.add_argument("--provider", choices=["auto", "cloudflare", "pollinations"], default="auto")
    parser.add_argument("--no-ai", action="store_true", help="Skip AI background generation and use bright comic SVG fallback")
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
