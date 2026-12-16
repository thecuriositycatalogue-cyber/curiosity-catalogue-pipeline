#!/usr/bin/env python3
"""Render 3 distinct 1280x720 stickman A/B Test & Compare thumbnails for '5-pm-brain-freeze'."""

from __future__ import annotations

import re
from pathlib import Path
import cairosvg

BASE_DIR = Path.home() / "youtube-channel"
COMPONENTS_DIR = BASE_DIR / "assets/components"
OUTPUT_DIR = BASE_DIR / "output"
PROJECT_DIR = BASE_DIR / "projects/5-pm-brain-freeze"


def load_pose_inner(pose: str) -> str:
    raw = (COMPONENTS_DIR / "poses" / f"{pose}.svg").read_text(encoding="utf-8")
    m = re.search(r"<svg[^>]*>(.*)</svg>", raw, flags=re.DOTALL)
    return m.group(1).strip() if m else ""


def thumb_a_svg() -> str:
    """Variant A: 'STUCK HERE' — split white/navy stage, stressed stickman + giant 2 MIN email + red padlock."""
    pose = load_pose_inner("stressed")
    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="720" viewBox="0 0 1280 720">
  <rect x="0" y="0" width="760" height="720" fill="#FFFFFF"/>
  <rect x="760" y="0" width="520" height="720" fill="#1E3563"/>
  <line x1="760" y1="0" x2="760" y2="720" stroke="#000000" stroke-width="6"/>
  <rect x="0" y="610" width="1280" height="110" fill="#808080"/>
  <line x1="0" y1="610" x2="1280" y2="610" stroke="#000000" stroke-width="6"/>

  <!-- Bold 2-word overlay -->
  <rect x="44" y="42" width="530" height="112" rx="12" fill="#E53935" stroke="#000000" stroke-width="6"/>
  <text x="309" y="118" font-family="DejaVu Sans, sans-serif" font-size="70" font-weight="900" fill="#FFFFFF" text-anchor="middle">STUCK HERE</text>

  <!-- Stickman stressed on left -->
  <g transform="translate(80, 120) scale(1.0)">
    {pose}
  </g>

  <!-- Desk & Laptop -->
  <rect x="450" y="470" width="240" height="28" fill="#C69C6D" stroke="#000000" stroke-width="5"/>
  <polygon points="485,470 645,470 675,380 515,380" fill="#D9D9D9" stroke="#000000" stroke-width="5" stroke-linejoin="round"/>
  <rect x="522" y="394" width="120" height="62" fill="#FFFFFF" stroke="#000000" stroke-width="4"/>
  <line x1="538" y1="418" x2="626" y2="418" stroke="#000000" stroke-width="5"/>
  <line x1="538" y1="436" x2="598" y2="436" stroke="#E53935" stroke-width="5"/>

  <!-- Big Red Arrow pointing at tiny email box -->
  <path d="M 650 320 L 790 250 L 775 222 L 855 245 L 818 316 L 804 288 L 664 358 Z" fill="#E53935" stroke="#000000" stroke-width="5" stroke-linejoin="round"/>

  <!-- Tiny Email + Giant Red Padlock on Navy side -->
  <rect x="875" y="130" width="320" height="210" rx="14" fill="#FFFFFF" stroke="#000000" stroke-width="6"/>
  <polyline points="875,138 1035,245 1195,138" fill="none" stroke="#000000" stroke-width="6" stroke-linejoin="round"/>
  <circle cx="1175" cy="145" r="34" fill="#E53935" stroke="#000000" stroke-width="5"/>
  <text x="1175" y="162" font-family="DejaVu Sans, sans-serif" font-size="44" font-weight="900" fill="#FFFFFF" text-anchor="middle">1</text>

  <!-- Padlock over bottom right -->
  <path d="M 980 420 L 980 385 A 55 55 0 0 1 1090 385 L 1090 420" fill="none" stroke="#FFFFFF" stroke-width="18" stroke-linecap="round"/>
  <path d="M 980 420 L 980 385 A 55 55 0 0 1 1090 385 L 1090 420" fill="none" stroke="#000000" stroke-width="6" stroke-linecap="round"/>
  <rect x="950" y="418" width="170" height="140" rx="16" fill="#E53935" stroke="#000000" stroke-width="6"/>
  <circle cx="1035" cy="476" r="18" fill="#000000"/>
  <rect x="1026" y="486" width="18" height="36" fill="#000000"/>
</svg>'''


def thumb_b_svg() -> str:
    """Variant B: 'DOPAMINE TRAP' — crisp white background, stickman caught in red ring beside 5:00 clock."""
    pose = load_pose_inner("shocked")
    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="720" viewBox="0 0 1280 720">
  <rect x="0" y="0" width="1280" height="720" fill="#FFFFFF"/>
  <rect x="0" y="610" width="1280" height="110" fill="#C69C6D"/>
  <line x1="0" y1="610" x2="1280" y2="610" stroke="#000000" stroke-width="6"/>

  <!-- Top Banner -->
  <rect x="48" y="38" width="760" height="118" rx="12" fill="#000000"/>
  <text x="305" y="118" font-family="DejaVu Sans, sans-serif" font-size="68" font-weight="900" fill="#FFFFFF" text-anchor="middle">DOPAMINE</text>
  <text x="645" y="118" font-family="DejaVu Sans, sans-serif" font-size="68" font-weight="900" fill="#E53935" text-anchor="middle">TRAP</text>

  <!-- Giant Red Trap Ring around shocked stickman -->
  <circle cx="320" cy="390" r="210" fill="#FDECEA" stroke="#E53935" stroke-width="14" stroke-dasharray="28 14"/>
  <g transform="translate(120, 110) scale(1.0)">
    {pose}
  </g>

  <!-- Red Warning Arrow -->
  <path d="M 555 370 L 740 370 L 740 330 L 820 400 L 740 470 L 740 430 L 555 430 Z" fill="#E53935" stroke="#000000" stroke-width="6" stroke-linejoin="round"/>

  <!-- Giant 5:00 Clock Card -->
  <circle cx="1025" cy="360" r="195" fill="#FFFFFF" stroke="#000000" stroke-width="10"/>
  <circle cx="1025" cy="360" r="165" fill="#FFFFFF" stroke="#E53935" stroke-width="6"/>
  <line x1="1025" y1="360" x2="1025" y2="230" stroke="#000000" stroke-width="12" stroke-linecap="round"/>
  <line x1="1025" y1="360" x2="1125" y2="415" stroke="#E53935" stroke-width="12" stroke-linecap="round"/>
  <circle cx="1025" cy="360" r="14" fill="#000000"/>
  <rect x="935" y="510" width="180" height="68" rx="10" fill="#E53935" stroke="#000000" stroke-width="5"/>
  <text x="1025" y="560" font-family="DejaVu Sans, sans-serif" font-size="46" font-weight="900" fill="#FFFFFF" text-anchor="middle">5:00</text>
</svg>'''


def thumb_c_svg() -> str:
    """Variant C: 'SYSTEM LOCKED' — navy brain-overload stage, stickman + 95% FULL red meter."""
    pose = load_pose_inner("stressed")
    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="720" viewBox="0 0 1280 720">
  <rect x="0" y="0" width="1280" height="720" fill="#1E3563"/>

  <!-- Big White Speech/Brain Panel on right -->
  <rect x="520" y="185" width="700" height="465" rx="28" fill="#FFFFFF" stroke="#000000" stroke-width="8"/>

  <!-- Bold 2-word headline -->
  <rect x="48" y="38" width="780" height="115" rx="12" fill="#E53935" stroke="#000000" stroke-width="6"/>
  <text x="438" y="116" font-family="DejaVu Sans, sans-serif" font-size="70" font-weight="900" fill="#FFFFFF" text-anchor="middle">SYSTEM LOCKED</text>

  <!-- Stickman in white circle cutout on left -->
  <circle cx="265" cy="435" r="205" fill="#FFFFFF" stroke="#000000" stroke-width="8"/>
  <g transform="translate(105, 225) scale(0.80)">
    {pose}
  </g>

  <!-- 99% Red Overload Meter + Padlocked Envelope inside panel (only 2 words total on thumb!) -->
  <rect x="575" y="245" width="590" height="105" rx="14" fill="#E6E6E6" stroke="#000000" stroke-width="6"/>
  <rect x="583" y="253" width="555" height="89" rx="8" fill="#E53935"/>
  <text x="860" y="316" font-family="DejaVu Sans, sans-serif" font-size="52" font-weight="900" fill="#FFFFFF" text-anchor="middle">99%</text>

  <!-- Simple Envelope + Red X visual below bar -->
  <rect x="705" y="405" width="330" height="195" rx="14" fill="#FDECEA" stroke="#000000" stroke-width="6"/>
  <polyline points="705,415 870,515 1035,415" fill="none" stroke="#000000" stroke-width="6" stroke-linejoin="round"/>
  <line x1="770" y1="435" x2="970" y2="575" stroke="#E53935" stroke-width="18" stroke-linecap="round"/>
  <line x1="970" y1="435" x2="770" y2="575" stroke="#E53935" stroke-width="18" stroke-linecap="round"/>
</svg>'''


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PROJECT_DIR.mkdir(parents=True, exist_ok=True)
    specs = [
        ("A", thumb_a_svg()),
        ("B", thumb_b_svg()),
        ("C", thumb_c_svg()),
    ]
    for label, svg in specs:
        svg_path = PROJECT_DIR / f"thumb_{label}.svg"
        png_path = OUTPUT_DIR / f"5-pm-brain-freeze_thumb_{label}.png"
        svg_path.write_text(svg, encoding="utf-8")
        cairosvg.svg2png(bytestring=svg.encode("utf-8"), write_to=str(png_path), output_width=1280, output_height=720)
        print(f"Rendered {png_path}")


if __name__ == "__main__":
    main()
