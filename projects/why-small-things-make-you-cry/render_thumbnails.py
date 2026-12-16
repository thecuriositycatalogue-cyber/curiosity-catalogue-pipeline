#!/usr/bin/env python3
"""Render 3 distinct 1280x720 stickman A/B Test & Compare thumbnails for 'why-small-things-make-you-cry'."""

from __future__ import annotations

import re
from pathlib import Path
import cairosvg

BASE_DIR = Path.home() / "youtube-channel"
COMPONENTS_DIR = BASE_DIR / "assets/components"
OUTPUT_DIR = BASE_DIR / "output"
PROJECT_DIR = BASE_DIR / "projects/why-small-things-make-you-cry"


def load_pose_inner(pose: str) -> str:
    raw = (COMPONENTS_DIR / "poses" / f"{pose}.svg").read_text(encoding="utf-8")
    m = re.search(r"<svg[^>]*>(.*)</svg>", raw, flags=re.DOTALL)
    return m.group(1).strip() if m else ""


def thumb_a_svg() -> str:
    """Variant A: 'NOT WEAKNESS' — split white/navy stage, stickman + giant teardrop + 99% stress cup."""
    pose = load_pose_inner("stressed")
    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="720" viewBox="0 0 1280 720">
  <rect x="0" y="0" width="760" height="720" fill="#FFFFFF"/>
  <rect x="760" y="0" width="520" height="720" fill="#1E3563"/>
  <line x1="760" y1="0" x2="760" y2="720" stroke="#000000" stroke-width="6"/>
  <rect x="0" y="610" width="1280" height="110" fill="#808080"/>
  <line x1="0" y1="610" x2="1280" y2="610" stroke="#000000" stroke-width="6"/>

  <rect x="44" y="42" width="640" height="112" rx="12" fill="#E53935" stroke="#000000" stroke-width="6"/>
  <text x="364" y="118" font-family="DejaVu Sans, sans-serif" font-size="66" font-weight="900" fill="#FFFFFF" text-anchor="middle">NOT WEAKNESS</text>

  <g transform="translate(80, 120)">
    {pose}
  </g>

  <!-- Big bright blue tear drop on stickman cheek -->
  <path d="M 258 262 Q 245 288 258 298 Q 271 288 258 262 Z" fill="#6CA6DC" stroke="#000000" stroke-width="4"/>

  <!-- Dropped coffee cup -->
  <rect x="485" y="535" width="95" height="70" rx="8" fill="#C69C6D" stroke="#000000" stroke-width="5" transform="rotate(-35 530 570)"/>
  <ellipse cx="620" cy="598" rx="75" ry="18" fill="#6B4423" stroke="#000000" stroke-width="4"/>

  <path d="M 650 320 L 790 250 L 775 222 L 855 245 L 818 316 L 804 288 L 664 358 Z" fill="#E53935" stroke="#000000" stroke-width="5" stroke-linejoin="round"/>

  <!-- Overflowing Brain/Stress Bucket on Navy side -->
  <path d="M 890 190 L 920 500 L 1150 500 L 1180 190 Z" fill="#FFFFFF" stroke="#000000" stroke-width="7" stroke-linejoin="round"/>
  <path d="M 896 225 L 922 494 L 1148 494 L 1174 225 Z" fill="#E53935"/>
  <path d="M 1035 120 Q 1005 168 1035 184 Q 1065 168 1035 120 Z" fill="#6CA6DC" stroke="#000000" stroke-width="5"/>
  <text x="1035" y="385" font-family="DejaVu Sans, sans-serif" font-size="68" font-weight="900" fill="#FFFFFF" text-anchor="middle">99%</text>
</svg>'''


def thumb_b_svg() -> str:
    """Variant B: 'STRESS OVERFLOW' — white/tan stage, stickman in 99% gauge + spilled cup."""
    pose = load_pose_inner("shocked")
    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="720" viewBox="0 0 1280 720">
  <rect x="0" y="0" width="1280" height="720" fill="#FFFFFF"/>
  <rect x="0" y="610" width="1280" height="110" fill="#C69C6D"/>
  <line x1="0" y1="610" x2="1280" y2="610" stroke="#000000" stroke-width="6"/>

  <rect x="48" y="38" width="840" height="118" rx="12" fill="#000000"/>
  <text x="245" y="118" font-family="DejaVu Sans, sans-serif" font-size="64" font-weight="900" fill="#FFFFFF" text-anchor="middle">STRESS</text>
  <text x="640" y="118" font-family="DejaVu Sans, sans-serif" font-size="64" font-weight="900" fill="#E53935" text-anchor="middle">OVERFLOW</text>

  <circle cx="320" cy="390" r="205" fill="#FDECEA" stroke="#E53935" stroke-width="14" stroke-dasharray="28 14"/>
  <g transform="translate(120, 110)">
    {pose}
  </g>
  <path d="M 296 250 Q 282 280 296 292 Q 310 280 296 250 Z" fill="#6CA6DC" stroke="#000000" stroke-width="4"/>

  <path d="M 555 370 L 740 370 L 740 330 L 820 400 L 740 470 L 740 430 L 555 430 Z" fill="#E53935" stroke="#000000" stroke-width="6" stroke-linejoin="round"/>

  <!-- Big Overflowing Bucket -->
  <path d="M 865 205 L 900 530 L 1160 530 L 1195 205 Z" fill="#E6E6E6" stroke="#000000" stroke-width="8" stroke-linejoin="round"/>
  <path d="M 870 220 L 904 522 L 1156 522 L 1190 220 Z" fill="#E53935"/>
  <path d="M 865 205 Q 830 275 848 330" fill="none" stroke="#6CA6DC" stroke-width="16" stroke-linecap="round"/>
  <path d="M 1195 205 Q 1230 275 1212 330" fill="none" stroke="#6CA6DC" stroke-width="16" stroke-linecap="round"/>
  <text x="1030" y="395" font-family="DejaVu Sans, sans-serif" font-size="72" font-weight="900" fill="#FFFFFF" text-anchor="middle">100%</text>
</svg>'''


def thumb_c_svg() -> str:
    """Variant C: 'HIDDEN RELIEF' — navy stage, stickman + green autonomic brake curve."""
    pose = load_pose_inner("stressed")
    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="720" viewBox="0 0 1280 720">
  <rect x="0" y="0" width="1280" height="720" fill="#1E3563"/>
  <rect x="520" y="185" width="700" height="465" rx="28" fill="#FFFFFF" stroke="#000000" stroke-width="8"/>

  <rect x="48" y="38" width="740" height="115" rx="12" fill="#E53935" stroke="#000000" stroke-width="6"/>
  <text x="418" y="116" font-family="DejaVu Sans, sans-serif" font-size="68" font-weight="900" fill="#FFFFFF" text-anchor="middle">HIDDEN RELIEF</text>

  <circle cx="265" cy="435" r="205" fill="#FFFFFF" stroke="#000000" stroke-width="8"/>
  <g transform="translate(105, 225) scale(0.80)">
    {pose}
  </g>
  <path d="M 248 338 Q 238 358 248 368 Q 258 358 248 338 Z" fill="#6CA6DC" stroke="#000000" stroke-width="3"/>

  <!-- Autonomic Spike -> Green Parasympathetic Drop Graph -->
  <line x1="590" y1="575" x2="1150" y2="575" stroke="#000000" stroke-width="6"/>
  <line x1="590" y1="245" x2="590" y2="575" stroke="#000000" stroke-width="6"/>
  <path d="M 600 500 L 735 280 L 820 265" fill="none" stroke="#E53935" stroke-width="14" stroke-linecap="round" stroke-linejoin="round"/>
  <path d="M 820 265 Q 940 490 1135 510" fill="none" stroke="#4CA62B" stroke-width="14" stroke-linecap="round"/>
  <circle cx="820" cy="265" r="22" fill="#6CA6DC" stroke="#000000" stroke-width="5"/>
</svg>'''


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PROJECT_DIR.mkdir(parents=True, exist_ok=True)
    for label, svg in [("A", thumb_a_svg()), ("B", thumb_b_svg()), ("C", thumb_c_svg())]:
        (PROJECT_DIR / f"thumb_{label}.svg").write_text(svg, encoding="utf-8")
        png = OUTPUT_DIR / f"why-small-things-make-you-cry_thumb_{label}.png"
        cairosvg.svg2png(bytestring=svg.encode("utf-8"), write_to=str(png), output_width=1280, output_height=720)
        print(f"Rendered {png}")


if __name__ == "__main__":
    main()
