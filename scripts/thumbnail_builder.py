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


def build_bright_comic_fallback_svg(spec: ThumbnailSpec, seed_prefix: str = "thumb") -> str:
    seed = f"{seed_prefix}_{spec.label}"
    parts: list[str] = [
        _theme_backdrop_svg(spec.env_theme, seed),
        '<polygon points="640,220 690,340 820,300 735,410 845,485 705,495 660,625 585,505 445,520 535,410 435,315 575,345" '
        'fill="#FFF9B0" stroke="#16181D" stroke-width="4" opacity="0.85"/>',
        hd.draw_icon_svg(
            spec.metaphor,
            cx=870.0,
            cy=430.0,
            size=265.0,
            dark_bg=False,
            seed=f"{seed}_meta",
        ),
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
    if cairosvg is None:
        tmp = Path(f"/tmp/{seed_prefix}_{spec.label}.png")
        cfg = ct.CpuThumbConfig(slug=seed_prefix, hook="", layout="comic_burst", expression=spec.expression, metaphor=spec.metaphor)
        ct.render_long_thumbnail(cfg, tmp)
        with Image.open(tmp) as im:
            return im.convert("RGB")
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
    return [
        ThumbnailSpec(
            label="A",
            headline=hook_a,
            scene_prompt=f"bright sunny colorful comic office room, shocked round-head stickman reacting to {topic_desc}",
            headline_color=YELLOW_HOOK,
            env_theme="office",
            expression="shocked",
            metaphor="brain",
        ),
        ThumbnailSpec(
            label="B",
            headline="NOT YOUR FAULT",
            scene_prompt=f"bright golden savannah under sunny blue sky, expressive stickman reacting to {topic_desc}",
            headline_color=WHITE_HOOK,
            env_theme="savannah",
            expression="stressed",
            metaphor="clock",
        ),
        ThumbnailSpec(
            label="C",
            headline="BRAIN GLITCH?",
            scene_prompt=f"bright lively city street, wide-eyed stickman pointing at glowing brain prop depicting {topic_desc}",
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
        cpu_paths = ct.render_cpu_ab_set(
            slug=slug,
            title=ep_title,
            out_dir=out_dir,
            explicit_hook=explicit_hook,
            also_short_cover=True,
        )
        written = [cpu_paths[k] for k in ("thumb_A", "thumb_B", "thumb_C") if k in cpu_paths]
        for p in written:
            print(f"Rendered {p} (bg=cpu_high_ctr_v2)", flush=True)
        if "short_cover" in cpu_paths:
            print(f"Rendered {cpu_paths['short_cover']} (bg=cpu_short_cover_1080x1920)", flush=True)
        return written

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
