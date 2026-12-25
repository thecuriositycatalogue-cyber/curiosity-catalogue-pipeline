#!/usr/bin/env python3
"""Zero-cost CPU YouTube Shorts clipper (1080x1920 vertical 9:16).

Extracts the opening 32-45s hook from a rendered 16:9 episode (`final_1080p.mp4`),
snapping cleanly to a sentence boundary from `captions.srt` when available,
and renders a crisp 1080x1920 vertical Short with:
  - Blurred ambient 9:16 backdrop
  - Full-width centered 16:9 animation window (zero cropped stickman visuals)
  - Subtle bottom CTA pill directing viewers to the full episode
  - Smooth audio fade-out + ready-to-post `short_metadata.json`
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
from typing import Any

DEFAULT_MIN_SEC = 32.0
DEFAULT_TARGET_SEC = 38.0
DEFAULT_MAX_SEC = 46.0
FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
)


def _parse_srt_end_times(srt_path: Path | None) -> list[float]:
    if not srt_path or not srt_path.exists():
        return []
    raw = srt_path.read_text(encoding="utf-8", errors="ignore")
    ends: list[float] = []
    for match in re.finditer(r"-->\s*(\d{2}):(\d{2}):(\d{2})[,.](\d{3})", raw):
        hh, mm, ss, ms = map(int, match.groups())
        ends.append(hh * 3600 + mm * 60 + ss + ms / 1000.0)
    return sorted(ends)


def _probe_duration(video_path: Path) -> float | None:
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(video_path),
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        return None
    try:
        return float(proc.stdout.strip().splitlines()[0])
    except Exception:
        return None


def pick_short_cutoff(
    video_duration: float,
    srt_end_times: list[float],
    *,
    min_sec: float = DEFAULT_MIN_SEC,
    target_sec: float = DEFAULT_TARGET_SEC,
    max_sec: float = DEFAULT_MAX_SEC,
) -> float:
    """Pick a clean Short duration snapped to the nearest caption end inside [min_sec, max_sec]."""
    cap = min(video_duration, max_sec)
    if video_duration <= min_sec:
        return max(5.0, round(video_duration, 2))
    candidates = [t for t in srt_end_times if min_sec <= t <= cap]
    if candidates:
        best = min(candidates, key=lambda t: abs(t - target_sec))
        return round(min(best + 0.15, video_duration), 2)
    return round(min(target_sec, cap), 2)


def _escape_drawtext(text: str) -> str:
    return (
        str(text or "")
        .replace("\\", "\\\\")
        .replace(":", "\\:")
        .replace("'", "\\'")
        .replace("%", "\\%")
    )


def build_short(
    *,
    video_path: Path,
    out_path: Path,
    title: str,
    hook_text: str = "",
    srt_path: Path | None = None,
    min_sec: float = DEFAULT_MIN_SEC,
    target_sec: float = DEFAULT_TARGET_SEC,
    max_sec: float = DEFAULT_MAX_SEC,
) -> dict[str, Any]:
    """Render a 1080x1920 vertical Short + companion short_metadata.json."""
    if not video_path.exists():
        raise FileNotFoundError(f"Source video not found: {video_path}")

    total_dur = _probe_duration(video_path) or target_sec
    srt_ends = _parse_srt_end_times(srt_path)
    cut_sec = pick_short_cutoff(
        total_dur,
        srt_ends,
        min_sec=min_sec,
        target_sec=target_sec,
        max_sec=max_sec,
    )
    fade_start = max(0.0, round(cut_sec - 0.5, 2))

    font_path = next((p for p in FONT_CANDIDATES if Path(p).exists()), None)
    top_label = _escape_drawtext((hook_text or title)[:38].upper())
    cta_label = _escape_drawtext("Full breakdown on channel")

    # 1080x1920 vertical frame: blurred background + full-width centered 16:9 animation (1080x608)
    vf_parts = [
        "[0:v]split=2[bg][fg]",
        "[bg]scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,boxblur=24:6,eq=brightness=-0.12[bg_blur]",
        "[fg]scale=1080:-2[fg_scaled]",
        "[bg_blur][fg_scaled]overlay=(W-w)/2:(H-h)/2[comp]",
    ]
    if font_path:
        vf_parts.append(
            f"[comp]drawtext=fontfile='{font_path}':text='{top_label}':"
            f"fontcolor=#FFE600:fontsize=52:borderw=5:bordercolor=black:"
            f"x=(w-text_w)/2:y=320,"
            f"drawtext=fontfile='{font_path}':text='{cta_label}':"
            f"fontcolor=white:fontsize=36:box=1:boxcolor=black@0.65:boxborderw=18:"
            f"x=(w-text_w)/2:y=1470[outv]"
        )
    else:
        vf_parts.append("[comp]copy[outv]")

    filter_complex = ";".join(vf_parts)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-t",
        f"{cut_sec:.2f}",
        "-i",
        str(video_path),
        "-filter_complex",
        filter_complex,
        "-map",
        "[outv]",
        "-map",
        "0:a:0?",
        "-af",
        f"afade=t=out:st={fade_start:.2f}:d=0.5",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "22",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-movflags",
        "+faststart",
        str(out_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg Short render failed: {proc.stderr.strip()}")

    clean_title = re.sub(r"\s+", " ", str(title or "")).strip()
    trimmed = clean_title if len(clean_title) <= 52 else clean_title[:52].rsplit(" ", 1)[0].rstrip(" -:;,.!?")
    short_title = f"{trimmed} #shorts"
    meta = {
        "title": short_title,
        "duration_sec": cut_sec,
        "output_path": str(out_path),
        "description": (
            f"{clean_title}\n\n"
            "Watch the full animated psychology breakdown linked below on The Curiosity Catalogue.\n"
            "#shorts #psychology #brainfacts"
        ),
        "tags": ["shorts", "psychology", "human behavior", "brain facts", "the curiosity catalogue"],
    }
    meta_path = out_path.parent / "short_metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return meta


def main() -> int:
    parser = argparse.ArgumentParser(description="Build a 1080x1920 vertical YouTube Short from a 16:9 episode.")
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--title", required=True)
    parser.add_argument("--hook-text", default="")
    parser.add_argument("--srt", type=Path, default=None)
    args = parser.parse_args()

    meta = build_short(
        video_path=args.video,
        out_path=args.out,
        title=args.title,
        hook_text=args.hook_text,
        srt_path=args.srt,
    )
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
