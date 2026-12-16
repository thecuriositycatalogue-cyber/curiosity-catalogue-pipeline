#!/usr/bin/env python3
"""Segment checkpoint validator (ffprobe resume) and 3x3 visual QA contact sheet generator."""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

DEFAULT_OUTPUT_DIR = Path.home() / "youtube-channel/output"


def run_cmd(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    """Run a subprocess command cleanly without raising."""
    return subprocess.run(cmd, capture_output=True, text=True, check=False)


def probe_video_segment(path: Path, min_duration_sec: float = 0.5) -> tuple[bool, dict[str, Any]]:
    """Validate a rendered MP4 segment with ffprobe for resumable checkpointing."""
    if not path.exists() or path.stat().st_size < 1024:
        return False, {"file": str(path), "reason": "missing_or_empty"}
    if not shutil.which("ffprobe"):
        return False, {"file": str(path), "reason": "ffprobe_missing"}

    res = run_cmd([
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=codec_name,width,height,nb_frames:format=duration",
        "-of",
        "json",
        str(path),
    ])
    if res.returncode != 0 or not res.stdout.strip():
        return False, {"file": str(path), "reason": "ffprobe_failed"}

    try:
        data = json.loads(res.stdout)
    except json.JSONDecodeError:
        return False, {"file": str(path), "reason": "invalid_json"}

    streams = data.get("streams") or []
    fmt = data.get("format") or {}
    if not streams:
        return False, {"file": str(path), "reason": "no_video_stream"}

    stream = streams[0]
    duration = float(fmt.get("duration") or 0.0)
    width = int(stream.get("width") or 0)
    height = int(stream.get("height") or 0)
    if duration < min_duration_sec or width <= 0 or height <= 0:
        return False, {
            "file": str(path),
            "reason": "invalid_dimensions_or_duration",
            "duration": duration,
            "width": width,
            "height": height,
        }

    return True, {
        "file": str(path),
        "codec": stream.get("codec_name"),
        "width": width,
        "height": height,
        "duration_sec": round(duration, 3),
    }


def find_resume_checkpoint(segments_dir: Path, total_segments: int | None = None, prefix: str = "seg_") -> dict[str, Any]:
    """Scan seg_01.mp4..seg_NN.mp4 sequentially and return the first segment index to render."""
    idx = 1
    valid_segments: list[dict[str, Any]] = []
    while True:
        if total_segments is not None and idx > total_segments:
            break
        seg_path = segments_dir / f"{prefix}{idx:02d}.mp4"
        ok, info = probe_video_segment(seg_path)
        if not ok:
            break
        valid_segments.append(info)
        idx += 1

    return {
        "segments_dir": str(segments_dir),
        "completed_count": len(valid_segments),
        "valid_segments": [s["file"] for s in valid_segments],
        "resume_from_index": idx,
        "resume_segment_file": str(segments_dir / f"{prefix}{idx:02d}.mp4"),
        "all_complete": total_segments is not None and len(valid_segments) >= total_segments,
    }


def format_mmss(seconds: float) -> str:
    """Format seconds as MM:SS."""
    total = max(0, int(round(seconds)))
    return f"{total // 60:02d}:{total % 60:02d}"


def build_qa_contact_sheet(
    video_path: Path,
    out_grid_path: Path,
    cols: int = 3,
    rows: int = 3,
    tile_width: int = 640,
    tile_height: int = 360,
) -> Path:
    """Sample cols*rows frames across the video timeline into a labeled 3x3 QA contact sheet."""
    ok, info = probe_video_segment(video_path, min_duration_sec=0.2)
    if not ok:
        raise RuntimeError(f"Cannot build QA grid; invalid video {video_path}: {info}")
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg is required to extract QA frames.")

    duration = float(info["duration_sec"])
    count = cols * rows
    # Sample evenly between 4% and 96% of total duration to skip black edge frames.
    if count == 1 or duration <= 0.5:
        timestamps = [max(0.0, duration * 0.5)]
    else:
        timestamps = [duration * (0.04 + 0.92 * i / (count - 1)) for i in range(count)]

    tmp_dir = out_grid_path.parent / f".qa_tmp_{video_path.stem}"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    pad = 12
    header_h = 44
    canvas_w = cols * tile_width + (cols + 1) * pad
    canvas_h = header_h + rows * tile_height + (rows + 1) * pad
    sheet = Image.new("RGB", (canvas_w, canvas_h), (24, 24, 24))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    draw.text(
        (pad, 14),
        f"QA Contact Sheet: {video_path.name} | {info['width']}x{info['height']} | {format_mmss(duration)}",
        fill=(245, 245, 245),
        font=font,
    )

    try:
        for i, ts in enumerate(timestamps):
            frame_file = tmp_dir / f"tile_{i:02d}.png"
            run_cmd([
                "ffmpeg",
                "-y",
                "-ss",
                f"{ts:.3f}",
                "-i",
                str(video_path),
                "-frames:v",
                "1",
                "-vf",
                f"scale={tile_width}:{tile_height}:force_original_aspect_ratio=decrease,pad={tile_width}:{tile_height}:(ow-iw)/2:(oh-ih)/2:color=black",
                str(frame_file),
            ])
            r_idx, c_idx = divmod(i, cols)
            x0 = pad + c_idx * (tile_width + pad)
            y0 = header_h + pad + r_idx * (tile_height + pad)

            if frame_file.exists():
                with Image.open(frame_file) as tile_img:
                    sheet.paste(tile_img.convert("RGB"), (x0, y0))
            else:
                draw.rectangle([x0, y0, x0 + tile_width, y0 + tile_height], fill=(60, 20, 20))

            # Subtle outer tile frame + 5% title-safe margin guide + timestamp pill.
            draw.rectangle([x0, y0, x0 + tile_width - 1, y0 + tile_height - 1], outline=(90, 90, 90), width=1)
            mx, my = int(tile_width * 0.05), int(tile_height * 0.05)
            draw.rectangle([x0 + mx, y0 + my, x0 + tile_width - mx, y0 + tile_height - my], outline=(229, 57, 53), width=1)
            label = f"#{i + 1}  {format_mmss(ts)}"
            draw.rectangle([x0 + 8, y0 + 8, x0 + 92, y0 + 28], fill=(0, 0, 0))
            draw.text((x0 + 14, y0 + 12), label, fill=(255, 255, 255), font=font)

        out_grid_path.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(out_grid_path, format="PNG")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return out_grid_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Checkpoint segment validator and 3x3 QA contact sheet generator.")
    parser.add_argument("--slug", help="Project slug inside ~/youtube-channel/output/")
    parser.add_argument("--video", type=Path, help="Explicit video path for 3x3 QA grid")
    parser.add_argument("--out", type=Path, help="Output PNG path for QA grid (default: output/<slug>_qa_grid.png)")
    parser.add_argument("--segments-dir", type=Path, help="Directory holding seg_01.mp4..seg_NN.mp4 checkpoints")
    parser.add_argument("--total-segments", type=int, help="Expected total segment count for resume check")
    args = parser.parse_args()

    result: dict[str, Any] = {}
    if args.segments_dir:
        result["checkpoint"] = find_resume_checkpoint(args.segments_dir, total_segments=args.total_segments)

    video_path = args.video or (DEFAULT_OUTPUT_DIR / f"{args.slug}_final.mp4" if args.slug else None)
    if video_path:
        grid_path = args.out or (
            DEFAULT_OUTPUT_DIR / f"{args.slug}_qa_grid.png" if args.slug else video_path.with_name(f"{video_path.stem}_qa_grid.png")
        )
        saved = build_qa_contact_sheet(video_path, grid_path)
        result["qa_grid"] = str(saved)

    if not result:
        parser.error("Provide --slug, --video, or --segments-dir.")

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
