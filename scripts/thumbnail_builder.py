#!/usr/bin/env python3
"""Shared hand-drawn thumbnail generator enforcing Zenn visual rules and bottom-right safe zone."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import re
import sys
from typing import Any

import cairosvg

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import hand_drawn as hd  # noqa: E402

BASE_DIR = SCRIPT_DIR.parent
DEFAULT_OUTPUT_DIR = BASE_DIR / "output"
THUMB_WIDTH = 1280
THUMB_HEIGHT = 720
# Empty safe zone reserved for YouTube's duration badge (e.g., 10:15)
SAFE_ZONE_X = 940
SAFE_ZONE_Y = 540


@dataclass(frozen=True)
class ThumbnailSpec:
    label: str
    headline: str
    bg_color: str
    glow_color: str
    dark_bg: bool
    focal_mode: str  # "closeup_emotion" | "giant_metaphor"
    expression: str
    metaphor: str
    headline_color: str
    underline_color: str
    headline_x: float
    headline_y: float
    headline_size: int = 112
    persona: str = "narrator"


def validate_headline_word_count(headline: str) -> str:
    """Enforce the 0-3 word maximum for high mobile CTR thumbnails."""
    cleaned = " ".join(headline.strip().split())
    words = cleaned.split() if cleaned else []
    if len(words) > 3:
        raise ValueError(f"Thumbnail headline must be 0-3 words, got {len(words)}: {headline!r}")
    return cleaned


def build_thumbnail_svg(spec: ThumbnailSpec, seed_prefix: str = "thumb") -> str:
    """Render a 1280x720 hand-drawn SVG thumbnail with single focal point & empty bottom-right safe zone."""
    headline = validate_headline_word_count(spec.headline)
    ink = "#F5F7FA" if spec.dark_bg else hd.INK
    seed = f"{seed_prefix}_{spec.label}"

    if spec.focal_mode == "giant_metaphor":
        glow_cx, glow_cy = "61%", "47%"
    else:
        glow_cx, glow_cy = "38%", "56%"

    parts: list[str] = [
        f'<defs>{hd.focal_glow_def("thumbGlow", spec.glow_color, peak_opacity=0.45 if spec.dark_bg else 0.30)}</defs>',
        f'<rect x="0" y="0" width="{THUMB_WIDTH}" height="{THUMB_HEIGHT}" fill="{spec.bg_color}"/>',
        f'<ellipse cx="{glow_cx}" cy="{glow_cy}" rx="460" ry="340" fill="url(#thumbGlow)"/>',
    ]

    if spec.focal_mode == "giant_metaphor":
        # Massive central-upper metaphor kept clear of bottom-right safe zone (x>=940, y>=540)
        parts.append(
            hd.draw_icon_svg(
                spec.metaphor,
                cx=830.0,
                cy=395.0,
                size=345.0,
                dark_bg=spec.dark_bg,
                seed=f"{seed}_meta",
            )
        )
        # Zoomed reaction stickman anchored on left (head+shoulders fill >= 50% height)
        parts.append(
            hd.draw_stickman_svg(
                cx=285.0,
                ground_y=945.0,
                scale=1.95,
                expression=spec.expression,
                persona=spec.persona,
                pupil_dx=4.5,
                pupil_dy=-2.0,
                seed=f"{seed}_man",
                stroke_color=ink,
                head_fill="#FFFFFF",
                arms_mode="hold_head" if spec.expression in {"stressed", "crying"} else "default",
            )
        )
    else:
        # Zoomed-in emotion close-up filling 55%+ of frame height with clean headroom
        parts.append(
            hd.draw_stickman_svg(
                cx=370.0,
                ground_y=1120.0,
                scale=2.22,
                expression=spec.expression,
                persona=spec.persona,
                pupil_dx=3.0 if spec.metaphor else 0.0,
                pupil_dy=-1.5,
                seed=f"{seed}_man",
                stroke_color=ink,
                head_fill="#FFFFFF",
                arms_mode="hold_head" if spec.expression in {"stressed", "crying"} else "default",
            )
        )
        if spec.metaphor:
            # Secondary focal cue kept strictly in upper-right above y=480 (outside bottom-right safe zone)
            parts.append(
                hd.draw_icon_svg(
                    spec.metaphor,
                    cx=925.0,
                    cy=370.0,
                    size=215.0,
                    dark_bg=spec.dark_bg,
                    seed=f"{seed}_cue",
                )
            )

    if headline:
        # Hand-drawn massive marker text + organic underline (zero rounded pill boxes)
        parts.append(
            hd.marker_text(
                spec.headline_x,
                spec.headline_y,
                headline,
                size=spec.headline_size,
                fill=spec.headline_color,
                rotate=-1.8,
                stroke=hd.INK if spec.dark_bg else "#FFFFFF",
                stroke_width=8.0,
            )
        )
        ul_width = min(560.0, max(220.0, len(headline) * (spec.headline_size * 0.56)))
        parts.append(
            hd.marker_underline(
                spec.headline_x,
                spec.headline_y + 22.0,
                width=ul_width,
                color=spec.underline_color,
                thickness=12.0,
                seed=f"{seed}_ul",
            )
        )

    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{THUMB_WIDTH}" height="{THUMB_HEIGHT}" '
        f'viewBox="0 0 {THUMB_WIDTH} {THUMB_HEIGHT}">\n  '
        + "\n  ".join(parts)
        + "\n</svg>"
    )


PROJECT_THUMB_PRESETS: dict[str, list[ThumbnailSpec]] = {
    "why-small-things-make-you-cry": [
        ThumbnailSpec(
            label="A",
            headline="WHY CRY?",
            bg_color=hd.MOODY_NAVY,
            glow_color=hd.ACCENT_CYAN,
            dark_bg=True,
            focal_mode="closeup_emotion",
            expression="crying",
            metaphor="coffee",
            headline_color=hd.ACCENT_AMBER,
            underline_color=hd.ACCENT_CYAN,
            headline_x=905.0,
            headline_y=145.0,
            headline_size=102,
        ),
        ThumbnailSpec(
            label="B",
            headline="99% FULL",
            bg_color=hd.WARM_PAPER,
            glow_color=hd.ACCENT_RED,
            dark_bg=False,
            focal_mode="giant_metaphor",
            expression="shocked",
            metaphor="bucket",
            headline_color=hd.ACCENT_RED,
            underline_color=hd.ACCENT_AMBER,
            headline_x=840.0,
            headline_y=130.0,
            headline_size=108,
        ),
        ThumbnailSpec(
            label="C",
            headline="LAST DROP",
            bg_color=hd.MOODY_SLATE,
            glow_color=hd.ACCENT_AMBER,
            dark_bg=True,
            focal_mode="closeup_emotion",
            expression="crying",
            metaphor="tear",
            headline_color="#FFFFFF",
            underline_color=hd.ACCENT_CYAN,
            headline_x=905.0,
            headline_y=142.0,
            headline_size=96,
        ),
    ],
    "5-pm-brain-freeze": [
        ThumbnailSpec(
            label="A",
            headline="5:00 FREEZE",
            bg_color=hd.MOODY_NAVY,
            glow_color=hd.ACCENT_AMBER,
            dark_bg=True,
            focal_mode="closeup_emotion",
            expression="stressed",
            metaphor="email",
            headline_color=hd.ACCENT_AMBER,
            underline_color=hd.ACCENT_RED,
            headline_x=895.0,
            headline_y=142.0,
            headline_size=88,
        ),
        ThumbnailSpec(
            label="B",
            headline="STUCK?",
            bg_color=hd.WARM_PAPER,
            glow_color=hd.ACCENT_RED,
            dark_bg=False,
            focal_mode="giant_metaphor",
            expression="shocked",
            metaphor="clock",
            headline_color=hd.ACCENT_RED,
            underline_color=hd.ACCENT_AMBER,
            headline_x=835.0,
            headline_y=132.0,
            headline_size=118,
        ),
        ThumbnailSpec(
            label="C",
            headline="99% RAM",
            bg_color=hd.MOODY_SLATE,
            glow_color=hd.ACCENT_CYAN,
            dark_bg=True,
            focal_mode="giant_metaphor",
            expression="stressed",
            metaphor="lock",
            headline_color="#FFFFFF",
            underline_color=hd.ACCENT_RED,
            headline_x=840.0,
            headline_y=132.0,
            headline_size=106,
        ),
    ],
    "quietest-person-in-the-room": [
        ThumbnailSpec(
            label="A",
            headline="CALM WINS",
            bg_color=hd.MOODY_NAVY,
            glow_color=hd.ACCENT_CYAN,
            dark_bg=True,
            focal_mode="closeup_emotion",
            expression="happy",
            metaphor="brain",
            headline_color=hd.ACCENT_AMBER,
            underline_color=hd.ACCENT_CYAN,
            headline_x=905.0,
            headline_y=142.0,
            headline_size=98,
        ),
        ThumbnailSpec(
            label="B",
            headline="SAY LESS",
            bg_color=hd.WARM_PAPER,
            glow_color=hd.ACCENT_RED,
            dark_bg=False,
            focal_mode="giant_metaphor",
            expression="shocked",
            metaphor="clock",
            headline_color=hd.ACCENT_RED,
            underline_color=hd.ACCENT_AMBER,
            headline_x=845.0,
            headline_y=132.0,
            headline_size=108,
        ),
        ThumbnailSpec(
            label="C",
            headline="NO PANIC",
            bg_color=hd.MOODY_SLATE,
            glow_color=hd.ACCENT_AMBER,
            dark_bg=True,
            focal_mode="closeup_emotion",
            expression="stressed",
            metaphor="lock",
            headline_color="#FFFFFF",
            underline_color=hd.ACCENT_RED,
            headline_x=905.0,
            headline_y=142.0,
            headline_size=102,
        ),
    ],
    "why-you-sound-smarter-in-your-head": [
        ThumbnailSpec(
            label="A",
            headline="BRAIN ≠ MOUTH",
            bg_color=hd.MOODY_NAVY,
            glow_color=hd.ACCENT_AMBER,
            dark_bg=True,
            focal_mode="closeup_emotion",
            expression="stressed",
            metaphor="brain",
            headline_color=hd.ACCENT_AMBER,
            underline_color=hd.ACCENT_CYAN,
            headline_x=885.0,
            headline_y=142.0,
            headline_size=84,
        ),
        ThumbnailSpec(
            label="B",
            headline="MIND BLANK",
            bg_color=hd.WARM_PAPER,
            glow_color=hd.ACCENT_RED,
            dark_bg=False,
            focal_mode="giant_metaphor",
            expression="shocked",
            metaphor="lock",
            headline_color=hd.ACCENT_RED,
            underline_color=hd.ACCENT_AMBER,
            headline_x=840.0,
            headline_y=132.0,
            headline_size=102,
        ),
        ThumbnailSpec(
            label="C",
            headline="LOST WORDS",
            bg_color=hd.MOODY_SLATE,
            glow_color=hd.ACCENT_CYAN,
            dark_bg=True,
            focal_mode="closeup_emotion",
            expression="stressed",
            metaphor="clock",
            headline_color="#FFFFFF",
            underline_color=hd.ACCENT_RED,
            headline_x=895.0,
            headline_y=142.0,
            headline_size=92,
        ),
    ],
}


def default_specs_for_slug(slug: str, base_dir: Path = BASE_DIR) -> list[ThumbnailSpec]:
    """Return curated specs for known projects or synthesize 3 compliant specs from script/package."""
    if slug in PROJECT_THUMB_PRESETS:
        return PROJECT_THUMB_PRESETS[slug]

    words = [w.upper() for w in re.findall(r"[A-Za-z0-9]+", slug) if len(w) > 2]
    short = " ".join(words[:2]) if words else "THE TRAP"
    return [
        ThumbnailSpec("A", short, hd.MOODY_NAVY, hd.ACCENT_AMBER, True, "closeup_emotion", "shocked", "brain", hd.ACCENT_AMBER, hd.ACCENT_CYAN, 955.0, 140.0, 102),
        ThumbnailSpec("B", "WHY?", hd.WARM_PAPER, hd.ACCENT_RED, False, "giant_metaphor", "stressed", "clock", hd.ACCENT_RED, hd.ACCENT_AMBER, 305.0, 142.0, 130),
        ThumbnailSpec("C", "", hd.MOODY_SLATE, hd.ACCENT_CYAN, True, "closeup_emotion", "stressed", "lock", "#FFFFFF", hd.ACCENT_RED, 955.0, 140.0, 104),
    ]


def render_thumbnails_for_slug(
    slug: str,
    specs: list[ThumbnailSpec] | None = None,
    base_dir: Path = BASE_DIR,
    output_dir: Path | None = None,
    project_dir: Path | None = None,
) -> list[Path]:
    out_dir = output_dir or (base_dir / "output")
    proj_dir = project_dir or (base_dir / "projects" / slug)
    out_dir.mkdir(parents=True, exist_ok=True)
    proj_dir.mkdir(parents=True, exist_ok=True)

    chosen = specs or default_specs_for_slug(slug, base_dir=base_dir)
    written: list[Path] = []
    for spec in chosen:
        svg_text = build_thumbnail_svg(spec, seed_prefix=slug)
        svg_path = proj_dir / f"thumb_{spec.label}.svg"
        png_path = out_dir / f"{slug}_thumb_{spec.label}.png"
        svg_path.write_text(svg_text, encoding="utf-8")
        cairosvg.svg2png(
            bytestring=svg_text.encode("utf-8"),
            write_to=str(png_path),
            output_width=THUMB_WIDTH,
            output_height=THUMB_HEIGHT,
        )
        print(f"Rendered {png_path}")
        written.append(png_path)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="Render 3 Zenn hand-drawn A/B thumbnails with empty bottom-right safe zone.")
    parser.add_argument("--slug", required=True, help="Project slug inside projects/<slug>/")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--project-dir", type=Path)
    args = parser.parse_args()
    render_thumbnails_for_slug(args.slug, base_dir=BASE_DIR, output_dir=args.output_dir, project_dir=args.project_dir)


if __name__ == "__main__":
    main()
