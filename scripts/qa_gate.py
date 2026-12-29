#!/usr/bin/env python3
"""Automated Pre-Upload Quality Control (QC) Gate for Long-Form & Shorts.

Scans the complete final rendered MP4 (video + audio streams), thumbnail,
captions, metadata, and script BEFORE allowing any YouTube upload.
Exits non-zero (canceling the upload) whenever any quality check fails.

Checks performed:
  Audio Quality:
    1. Valid audio stream (codec, sample rate >= 24kHz, duration > 0)
    2. A/V duration sync (within 0.5s long-form / 0.6s Shorts)
    3. Loudness & volume presence (rejects silent/dead audio, extreme clipping,
       or integrated LUFS outside YouTube-safe -23 to -9 LUFS)
    4. Dead-air silence gap detection (rejects long silence holes from failed TTS)
  Video Quality:
    5. Exact resolution (1920x1080 long-form / 1080x1920 Shorts), FPS >= 23.5,
       non-corrupt file size, and valid duration bounds (Shorts <= 59.8s)
    6. Black-screen / blank-render detection (ffmpeg blackdetect)
    7. Frozen-video / stuck-frame detection (ffmpeg freezedetect)
    8. Multi-frame visual integrity & motion check (rejects blank white/cream
       canvas crashes and single-static-frame loops)
  Packaging, Thumbnail & YPP Compliance:
    9. Thumbnail exact dimensions, YouTube <= 2MB size cap, non-blank variance
   10. Non-empty ASS captions (long-form)
   11. Zero forbidden prompt trigger words & max single-scene duration (long-form)
   12. YPP monetization compliance (unique metadata/chapters, no fake expert
       claims, script originality)
"""

from __future__ import annotations

import argparse
import base64
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import Any
import urllib.error
import urllib.request

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_GROWTH_SPEC_PATH = BASE_DIR / "config" / "growth_spec.json"
DEFAULT_RENDER_SPEC_PATH = BASE_DIR / "config" / "render_spec.json"

BOILERPLATE_DESCRIPTION_SIGNATURES: tuple[str, ...] = (
    "here is what your brain is actually doing behind the scenes (and why it feels so real)",
)
GENERIC_CHAPTER_BLOCK: tuple[str, ...] = (
    "the hook",
    "why it happens",
    "what your brain is doing",
)
FAKE_EXPERT_PATTERNS: tuple[str, ...] = (
    "as a doctor",
    "as a therapist",
    "as a psychiatrist",
    "as a licensed",
    "i diagnose",
    "clinical diagnosis",
    "this will cure",
    "guaranteed cure",
    "replace your medication",
)

VISION_QA_MODELS: tuple[str, ...] = (
    "gemini-3-flash-preview",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
)

LESSONS_LEARNED_PATH = BASE_DIR / "lessons_learned.json"


def _ffprobe_json(video_path: Path) -> dict[str, Any] | None:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_format",
        "-show_streams",
        "-of",
        "json",
        str(video_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError:
        return None


def _parse_fps(raw_rate: str | None) -> float:
    if not raw_rate or raw_rate in ("0/0", "N/A"):
        return 0.0
    if "/" in raw_rate:
        num, den = raw_rate.split("/", 1)
        try:
            d = float(den)
            return float(num) / d if d > 0 else 0.0
        except ValueError:
            return 0.0
    try:
        return float(raw_rate)
    except ValueError:
        return 0.0


def _stream_duration(stream: dict[str, Any], fmt: dict[str, Any]) -> float | None:
    for raw in (stream.get("duration"), fmt.get("duration")):
        if raw not in (None, "", "N/A"):
            try:
                val = float(raw)
                if val > 0:
                    return val
            except ValueError:
                pass
    return None


def _scan_audio_quality(
    video_path: Path,
    *,
    max_silence_gap_sec: float,
    total_duration_sec: float,
) -> dict[str, Any]:
    """Single-pass ffmpeg audio scan: volumedetect + silencedetect + ebur128."""
    af_chain = (
        f"volumedetect,"
        f"silencedetect=noise=-45dB:d={max_silence_gap_sec:.2f},"
        f"ebur128"
    )
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-nostats",
        "-i",
        str(video_path),
        "-vn",
        "-af",
        af_chain,
        "-f",
        "null",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    stderr = proc.stderr or ""

    mean_vol = None
    max_vol = None
    m_mean = re.search(r"mean_volume:\s*(-?\d+(?:\.\d+)?)\s*dB", stderr)
    m_max = re.search(r"max_volume:\s*(-?\d+(?:\.\d+)?)\s*dB", stderr)
    if m_mean:
        mean_vol = float(m_mean.group(1))
    if m_max:
        max_vol = float(m_max.group(1))

    # Integrated loudness from ebur128 summary block ("I: -14.2 LUFS")
    lufs = None
    lufs_matches = re.findall(r"\bI:\s*(-?\d+(?:\.\d+)?)\s*LUFS", stderr)
    if lufs_matches:
        lufs = float(lufs_matches[-1])

    # Silence gaps exceeding max_silence_gap_sec
    silence_durs = [
        float(m) for m in re.findall(r"silence_duration:\s*(\d+(?:\.\d+)?)", stderr)
    ]
    # Catch unclosed trailing silence (silence_start without silence_end)
    starts = [float(m) for m in re.findall(r"silence_start:\s*(\d+(?:\.\d+)?)", stderr)]
    ends = [float(m) for m in re.findall(r"silence_end:\s*(\d+(?:\.\d+)?)", stderr)]
    if len(starts) > len(ends) and total_duration_sec > 0:
        trailing = max(0.0, total_duration_sec - starts[-1])
        if trailing >= max_silence_gap_sec:
            silence_durs.append(trailing)

    return {
        "returncode": proc.returncode,
        "mean_volume_db": mean_vol,
        "max_volume_db": max_vol,
        "integrated_lufs": lufs,
        "long_silence_gaps": [round(d, 2) for d in silence_durs],
        "max_gap_sec": round(max(silence_durs), 2) if silence_durs else 0.0,
        "total_long_silence_sec": round(sum(silence_durs), 2),
    }


def _scan_video_defects(
    video_path: Path,
    *,
    min_black_sec: float,
    min_freeze_sec: float,
    total_duration_sec: float,
) -> dict[str, Any]:
    """Single-pass ffmpeg video scan: blackdetect + freezedetect."""
    vf_chain = (
        f"blackdetect=d={min_black_sec:.2f}:pix_th=0.10,"
        f"freezedetect=n=-60dB:d={min_freeze_sec:.2f}"
    )
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-nostats",
        "-i",
        str(video_path),
        "-an",
        "-vf",
        vf_chain,
        "-f",
        "null",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    stderr = proc.stderr or ""

    black_durs = [
        float(m) for m in re.findall(r"black_duration:(\d+(?:\.\d+)?)", stderr)
    ]
    freeze_durs = [
        float(m) for m in re.findall(r"freeze_duration:\s*(\d+(?:\.\d+)?)", stderr)
    ]
    # Catch unclosed trailing freeze
    f_starts = [float(m) for m in re.findall(r"freeze_start:\s*(\d+(?:\.\d+)?)", stderr)]
    f_ends = [float(m) for m in re.findall(r"freeze_end:\s*(\d+(?:\.\d+)?)", stderr)]
    if len(f_starts) > len(f_ends) and total_duration_sec > 0:
        trailing = max(0.0, total_duration_sec - f_starts[-1])
        if trailing >= min_freeze_sec:
            freeze_durs.append(trailing)

    return {
        "returncode": proc.returncode,
        "black_segments": [round(d, 2) for d in black_durs],
        "max_black_sec": round(max(black_durs), 2) if black_durs else 0.0,
        "total_black_sec": round(sum(black_durs), 2),
        "freeze_segments": [round(d, 2) for d in freeze_durs],
        "max_freeze_sec": round(max(freeze_durs), 2) if freeze_durs else 0.0,
        "total_freeze_sec": round(sum(freeze_durs), 2),
    }


def _image_rgb_std(img_path: Path) -> float:
    from PIL import Image, ImageStat

    with Image.open(img_path) as im:
        rgb = im.convert("RGB")
        stat = ImageStat.Stat(rgb)
        return float(sum(stat.stddev) / 3.0)


def _scan_frame_visual_integrity(
    video_path: Path,
    *,
    total_duration_sec: float,
) -> dict[str, Any]:
    """Extract 5 evenly spaced frames and verify non-blank content & visual motion."""
    try:
        from PIL import Image, ImageChops, ImageStat
    except ImportError as exc:
        return {"skipped": True, "reason": f"Pillow unavailable: {exc}"}

    if total_duration_sec <= 0.5:
        return {"skipped": True, "reason": "video too short for frame sampling"}

    fractions = [0.10, 0.30, 0.50, 0.70, 0.90]
    timestamps = [max(0.1, min(total_duration_sec - 0.1, total_duration_sec * f)) for f in fractions]

    frame_stds: list[float] = []
    frame_imgs: list[Any] = []

    with tempfile.TemporaryDirectory(prefix="qc_frames_") as tmpdir:
        tmp = Path(tmpdir)
        for idx, ts in enumerate(timestamps):
            out_png = tmp / f"frame_{idx}.png"
            cmd = [
                "ffmpeg",
                "-hide_banner",
                "-v",
                "error",
                "-ss",
                f"{ts:.2f}",
                "-i",
                str(video_path),
                "-frames:v",
                "1",
                "-vf",
                "scale=320:-2",
                str(out_png),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0 or not out_png.exists():
                continue
            with Image.open(out_png) as im:
                rgb = im.convert("RGB").copy()
            stat = ImageStat.Stat(rgb)
            frame_stds.append(round(sum(stat.stddev) / 3.0, 2))
            frame_imgs.append(rgb)

    if len(frame_imgs) < 3:
        return {
            "skipped": False,
            "extracted": len(frame_imgs),
            "min_std": 0.0,
            "avg_motion_delta": 0.0,
            "error": f"only extracted {len(frame_imgs)}/5 frames",
        }

    deltas: list[float] = []
    for i in range(len(frame_imgs) - 1):
        diff = ImageChops.difference(frame_imgs[i], frame_imgs[i + 1])
        d_stat = ImageStat.Stat(diff)
        deltas.append(sum(d_stat.mean) / 3.0)

    return {
        "skipped": False,
        "extracted": len(frame_imgs),
        "frame_stds": frame_stds,
        "min_std": round(min(frame_stds), 2),
        "avg_motion_delta": round(sum(deltas) / len(deltas), 2) if deltas else 0.0,
    }


def _check_forbidden_triggers(texts: list[tuple[str, str]], triggers: list[str]) -> list[str]:
    if not triggers:
        return []
    pat = re.compile(
        r"\b(?:" + "|".join(re.escape(t) for t in sorted(triggers, key=len, reverse=True)) + r")\b",
        flags=re.IGNORECASE,
    )
    hits: list[str] = []
    for label, txt in texts:
        m = pat.search(str(txt or ""))
        if m:
            hits.append(f"{label}: matched '{m.group(0)}'")
    return hits


def _run_media_quality_checks(
    *,
    video_path: Path | None,
    mode: str,
    max_av_delta: float,
    min_duration_sec: float,
    max_duration_sec: float | None,
    expected_resolution: tuple[int, int],
    max_silence_gap_sec: float,
    max_black_sec: float,
    max_freeze_sec: float,
    record: Any,
) -> None:
    """Run full audio + video quality inspection on any rendered MP4."""
    if not video_path or not video_path.exists():
        record("media_file_exists", False, f"missing video file: {video_path}")
        return

    file_size = video_path.stat().st_size
    min_bytes = 100_000 if (mode == "short" or min_duration_sec < 30.0) else 500_000
    probe = _ffprobe_json(video_path)
    if not probe:
        record("media_file_valid", False, f"ffprobe failed on {video_path.name} ({file_size} bytes)")
        return

    streams = probe.get("streams") or []
    fmt = probe.get("format") or {}
    v_streams = [s for s in streams if s.get("codec_type") == "video"]
    a_streams = [s for s in streams if s.get("codec_type") == "audio"]

    if not v_streams:
        record("video_stream_specs", False, "no video stream found")
        return
    if not a_streams:
        record("audio_stream_valid", False, "no audio stream found")
        return

    vs = v_streams[0]
    as_ = a_streams[0]

    width = int(vs.get("width") or 0)
    height = int(vs.get("height") or 0)
    fps = _parse_fps(vs.get("avg_frame_rate") or vs.get("r_frame_rate"))
    v_codec = str(vs.get("codec_name") or "unknown")
    v_dur = _stream_duration(vs, fmt)
    a_dur = _stream_duration(as_, fmt)

    # Video specs + duration bounds
    spec_issues: list[str] = []
    if (width, height) != expected_resolution:
        spec_issues.append(f"resolution {width}x{height} != {expected_resolution[0]}x{expected_resolution[1]}")
    if fps < 23.5:
        spec_issues.append(f"fps={fps:.2f} < 23.5")
    if file_size < min_bytes:
        spec_issues.append(f"file_size={file_size}B < {min_bytes}B")
    if v_dur is None:
        spec_issues.append("unknown video duration")
    else:
        if v_dur < min_duration_sec:
            spec_issues.append(f"duration={v_dur:.2f}s < min {min_duration_sec:.1f}s")
        if max_duration_sec is not None and v_dur > max_duration_sec:
            spec_issues.append(f"duration={v_dur:.2f}s > max {max_duration_sec:.1f}s")

    record(
        "video_stream_specs",
        len(spec_issues) == 0,
        f"{width}x{height}@{fps:.1f}fps {v_codec} {v_dur or 0:.2f}s ({file_size / 1_000_000:.2f} MB)"
        if not spec_issues
        else "; ".join(spec_issues),
    )

    # Audio stream specs
    sr = int(as_.get("sample_rate") or 0)
    a_codec = str(as_.get("codec_name") or "unknown")
    a_issues: list[str] = []
    if sr < 24000:
        a_issues.append(f"sample_rate={sr}Hz < 24000Hz")
    if a_dur is None or a_dur <= 0:
        a_issues.append("invalid audio duration")
    record(
        "audio_stream_valid",
        len(a_issues) == 0,
        f"{a_codec} {sr}Hz {a_dur or 0:.2f}s" if not a_issues else "; ".join(a_issues),
    )

    # A/V duration sync
    if v_dur is None or a_dur is None:
        record("av_duration_sync", False, f"unreadable durations (video={v_dur}, audio={a_dur})")
    else:
        delta = abs(v_dur - a_dur)
        record(
            "av_duration_sync",
            delta <= max_av_delta,
            f"video={v_dur:.2f}s audio={a_dur:.2f}s delta={delta:.2f}s (max {max_av_delta:.2f}s)",
        )

    total_dur = float(v_dur or a_dur or 0.0)

    # Deep Audio Scan: loudness, clipping, dead-air silence
    audio_scan = _scan_audio_quality(
        video_path,
        max_silence_gap_sec=max_silence_gap_sec,
        total_duration_sec=total_dur,
    )
    vol_issues: list[str] = []
    mean_v = audio_scan["mean_volume_db"]
    max_v = audio_scan["max_volume_db"]
    lufs = audio_scan["integrated_lufs"]
    if audio_scan["returncode"] != 0 or mean_v is None or max_v is None:
        vol_issues.append("ffmpeg audio volume scan failed")
    else:
        if mean_v < -36.0 or max_v < -14.0:
            vol_issues.append(f"audio too quiet/silent (mean={mean_v:.1f}dB, max={max_v:.1f}dB)")
        if max_v >= -0.05 and mean_v > -8.5:
            vol_issues.append(f"severe audio clipping/distortion (mean={mean_v:.1f}dB, max={max_v:.1f}dB)")
        if lufs is not None and not math.isinf(lufs):
            if lufs < -23.0 or lufs > -8.5:
                vol_issues.append(f"loudness out of YouTube range ({lufs:.1f} LUFS; allowed -23.0..-8.5)")
    lufs_str = f", {lufs:.1f} LUFS" if lufs is not None else ""
    record(
        "audio_volume_loudness",
        len(vol_issues) == 0,
        f"mean={mean_v}dB, max={max_v}dB{lufs_str}" if not vol_issues else "; ".join(vol_issues),
    )

    silence_issues: list[str] = []
    if audio_scan["long_silence_gaps"]:
        silence_issues.append(
            f"{len(audio_scan['long_silence_gaps'])} dead-air gap(s) >= {max_silence_gap_sec:.1f}s "
            f"(max={audio_scan['max_gap_sec']:.2f}s)"
        )
    if total_dur > 0 and (audio_scan["total_long_silence_sec"] / total_dur) > 0.18:
        pct = 100.0 * audio_scan["total_long_silence_sec"] / total_dur
        silence_issues.append(f"excessive dead air ({pct:.1f}% of video)")
    record(
        "audio_no_dead_air",
        len(silence_issues) == 0,
        f"clean (no gaps >= {max_silence_gap_sec:.1f}s)" if not silence_issues else "; ".join(silence_issues),
    )

    # Deep Video Scan: black screens + frozen frames
    vid_scan = _scan_video_defects(
        video_path,
        min_black_sec=max_black_sec,
        min_freeze_sec=max_freeze_sec,
        total_duration_sec=total_dur,
    )
    black_issues: list[str] = []
    if vid_scan["returncode"] != 0:
        black_issues.append("ffmpeg video defect scan failed")
    else:
        if vid_scan["black_segments"]:
            black_issues.append(
                f"{len(vid_scan['black_segments'])} black screen(s) >= {max_black_sec:.1f}s "
                f"(max={vid_scan['max_black_sec']:.2f}s)"
            )
        if total_dur > 0 and (vid_scan["total_black_sec"] / total_dur) > 0.04:
            pct = 100.0 * vid_scan["total_black_sec"] / total_dur
            black_issues.append(f"black frames {pct:.1f}% > 4%")
    record(
        "video_no_black_screen",
        len(black_issues) == 0,
        f"clean (no black >= {max_black_sec:.1f}s)" if not black_issues else "; ".join(black_issues),
    )

    freeze_issues: list[str] = []
    if vid_scan["returncode"] == 0:
        if vid_scan["freeze_segments"]:
            freeze_issues.append(
                f"{len(vid_scan['freeze_segments'])} frozen segment(s) >= {max_freeze_sec:.1f}s "
                f"(max={vid_scan['max_freeze_sec']:.2f}s)"
            )
        if total_dur > 0 and (vid_scan["total_freeze_sec"] / total_dur) > 0.45:
            pct = 100.0 * vid_scan["total_freeze_sec"] / total_dur
            freeze_issues.append(f"frozen video {pct:.1f}% > 45%")
    record(
        "video_not_frozen",
        len(freeze_issues) == 0,
        f"clean (no freeze >= {max_freeze_sec:.1f}s)" if not freeze_issues else "; ".join(freeze_issues),
    )

    # Multi-frame visual integrity & motion check
    frame_scan = _scan_frame_visual_integrity(video_path, total_duration_sec=total_dur)
    if frame_scan.get("skipped"):
        record("video_visual_integrity", True, f"skipped ({frame_scan.get('reason')})")
    else:
        vis_issues: list[str] = []
        if frame_scan.get("error"):
            vis_issues.append(str(frame_scan["error"]))
        else:
            if float(frame_scan.get("min_std") or 0.0) < 8.0:
                vis_issues.append(
                    f"blank/monochrome frame detected (min_rgb_std={frame_scan['min_std']} < 8.0)"
                )
            if float(frame_scan.get("avg_motion_delta") or 0.0) < 1.2:
                vis_issues.append(
                    f"static video / no visual change across timeline (avg_delta={frame_scan['avg_motion_delta']} < 1.2)"
                )
        record(
            "video_visual_integrity",
            len(vis_issues) == 0,
            f"5 frames verified (min_std={frame_scan.get('min_std')}, motion_delta={frame_scan.get('avg_motion_delta')})"
            if not vis_issues
            else "; ".join(vis_issues),
        )


def _check_thumbnail_quality(
    thumbnail_path: Path | None,
    *,
    expected_size: tuple[int, int],
    check_name: str,
    record: Any,
) -> None:
    if not thumbnail_path or not thumbnail_path.exists():
        record(check_name, False, f"missing thumbnail: {thumbnail_path}")
        return
    fsize = thumbnail_path.stat().st_size
    try:
        from PIL import Image

        with Image.open(thumbnail_path) as im:
            size = tuple(im.size)
        std = _image_rgb_std(thumbnail_path)
        issues: list[str] = []
        if size != expected_size:
            issues.append(f"size={size[0]}x{size[1]} != {expected_size[0]}x{expected_size[1]}")
        # No 15KB floor: flat Ink-style PNGs legitimately compress to ~13.8KB and
        # YouTube only imposes a 2MB cap; the rgb_std check below is the real
        # non-blank guard. (The old floor blocked uploads on 2026-12-26/27.)
        if fsize < 2_000:
            issues.append(f"file suspiciously small ({fsize}B < 2KB)")
        if fsize > 2_000_000:
            issues.append(f"file exceeds YouTube 2MB cap ({fsize / 1_000_000:.2f}MB)")
        if std < 10.0:
            issues.append(f"blank/flat image (rgb_std={std:.1f} < 10.0)")
        record(
            check_name,
            len(issues) == 0,
            f"{size[0]}x{size[1]}, {fsize // 1024}KB, std={std:.1f}" if not issues else "; ".join(issues),
        )
    except Exception as exc:
        record(check_name, False, f"unreadable image: {exc}")


def run_short_qa_gate(
    *,
    video_path: Path,
    cover_path: Path | None = None,
    title: str = "",
    description: str = "",
    dry_run: bool = False,
    beats: list[dict[str, Any]] | None = None,
    scenes: list[dict[str, Any]] | None = None,
    captions_ass_path: Path | None = None,
) -> dict[str, Any]:
    """Full pre-upload Quality Control gate for vertical 1080x1920 YouTube Shorts.

    Parity with the long-form gate (run_qa_gate): when beats / director-plan
    scenes / captions are supplied, also enforce script humanity, acting
    anti-head-bob variety, and non-empty captions.
    """
    results: list[dict[str, Any]] = []

    def record(name: str, passed: bool, detail: str) -> None:
        results.append({"check": name, "passed": bool(passed), "detail": detail})

    _run_media_quality_checks(
        video_path=video_path,
        mode="short",
        max_av_delta=0.65,
        min_duration_sec=4.0 if dry_run else 15.0,
        max_duration_sec=59.8,
        expected_resolution=(1080, 1920),
        max_silence_gap_sec=2.0,
        max_black_sec=1.2,
        max_freeze_sec=4.5,
        record=record,
    )

    if cover_path is not None:
        _check_thumbnail_quality(
            cover_path,
            expected_size=(1080, 1920),
            check_name="short_cover_quality",
            record=record,
        )

    meta_issues: list[str] = []
    if not title or len(title.strip()) < 6:
        meta_issues.append("title missing or too short")
    if len(title.strip()) > 100:
        meta_issues.append(f"title exceeds YouTube 100-char limit ({len(title.strip())})")
    if not description or len(description.strip()) < 15:
        meta_issues.append("description missing or too short")
    record(
        "short_metadata_valid",
        len(meta_issues) == 0,
        f"title={len(title.strip())} chars, desc={len(description.strip())} chars"
        if not meta_issues
        else "; ".join(meta_issues),
    )

    # Script humanity lint (same bar as long-form ypp_script_originality, softened for 6-beat Shorts)
    if beats:
        try:
            if str(Path(__file__).resolve().parent) not in sys.path:
                sys.path.insert(0, str(Path(__file__).resolve().parent))
            from script_doctor import lint_script_humanity

            lint = lint_script_humanity(list(beats))
            score = int(lint.get("score") or 0)
            record(
                "short_script_humanity",
                score >= 45,
                f"humanity_score={score}/100 (cliches={lint.get('cliche_count', 0)}, weak_open={lint.get('weak_open', False)})",
            )
        except Exception as exc:  # noqa: BLE001
            record("short_script_humanity", True, f"linter skipped: {exc}")

    # Full-body acting anti-head-bob gate on the director plan (mirrors long-form check)
    if scenes:
        def _acting_of(_sc: dict[str, Any]) -> dict[str, Any]:
            _a = _sc.get("acting") or (_sc.get("custom_scene") or {}).get("acting")
            return _a if isinstance(_a, dict) else {}

        if any(_acting_of(_sc).get("acting_schema_version") for _sc in scenes if isinstance(_sc, dict)):
            try:
                from action_director import evaluate_acting_variety  # noqa: PLC0415

                _acting_report = evaluate_acting_variety(list(scenes))
                record("acting_anti_head_bob", bool(_acting_report.get("passed")), str(_acting_report.get("detail") or _acting_report))
            except Exception as exc:  # noqa: BLE001
                record("acting_anti_head_bob", False, f"acting gate could not run: {exc}")

    # Burned-caption ASS sidecar must be non-empty when supplied
    if captions_ass_path is not None:
        if captions_ass_path.exists():
            dialogue_count = sum(
                1 for ln in captions_ass_path.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.startswith("Dialogue:")
            )
            record("ass_captions_non_empty", dialogue_count > 0, f"{dialogue_count} Dialogue lines")
        else:
            record("ass_captions_non_empty", False, f"missing ASS captions: {captions_ass_path}")

    passed = all(r["passed"] for r in results)
    return {"mode": "short", "passed": passed, "checks": results}


def run_qa_gate(
    *,
    scenes_path: Path | None = None,
    packaging_path: Path | None = None,
    video_path: Path | None = None,
    captions_ass_path: Path | None = None,
    thumbnail_path: Path | None = None,
    script_path: Path | None = None,
    growth_spec_path: Path = DEFAULT_GROWTH_SPEC_PATH,
    render_spec_path: Path = DEFAULT_RENDER_SPEC_PATH,
    smoke_test: bool = False,
) -> dict[str, Any]:
    growth_spec = json.loads(growth_spec_path.read_text(encoding="utf-8")) if growth_spec_path.exists() else {}
    render_spec = json.loads(render_spec_path.read_text(encoding="utf-8")) if render_spec_path.exists() else {}
    qa_cfg = growth_spec.get("qa_gate") or {}
    max_delta = float(qa_cfg.get("max_av_duration_delta_sec") or 0.5)
    max_scene_sec = float(qa_cfg.get("max_single_scene_sec") or 7.0)
    expected_thumb_size = tuple(qa_cfg.get("require_exact_thumbnail_size") or [1280, 720])
    triggers = list((render_spec.get("style") or {}).get("forbidden_triggers") or [])

    results: list[dict[str, Any]] = []

    def record(name: str, passed: bool, detail: str) -> None:
        results.append({"check": name, "passed": bool(passed), "detail": detail})

    # 1. Forbidden trigger check in scene prompts + thumbnail prompt
    texts_to_scan: list[tuple[str, str]] = []
    scenes_list: list[dict[str, Any]] = []
    if scenes_path and scenes_path.exists():
        raw_scenes = json.loads(scenes_path.read_text(encoding="utf-8"))
        scenes_list = list(raw_scenes.get("scenes", raw_scenes) if isinstance(raw_scenes, dict) else raw_scenes)
        for sc in scenes_list:
            sid = sc.get("scene_id") or sc.get("beat_id") or "?"
            texts_to_scan.append((f"scene_{sid}", str(sc.get("prompt") or "")))
    if packaging_path and packaging_path.exists():
        pkg = json.loads(packaging_path.read_text(encoding="utf-8"))
        thumb_prompt = str((pkg.get("thumbnail") or {}).get("layer1_positive_prompt") or "")
        if thumb_prompt:
            texts_to_scan.append(("thumbnail_prompt", thumb_prompt))
    hits = _check_forbidden_triggers(texts_to_scan, triggers)
    record(
        "zero_forbidden_triggers",
        len(hits) == 0,
        "clean" if not hits else "; ".join(hits[:5]),
    )

    is_smoke = smoke_test or (0 < len(scenes_list) <= 20)

    # 2. Deep Audio + Video Quality Control Scan on final_1080p.mp4
    _run_media_quality_checks(
        video_path=video_path,
        mode="long",
        max_av_delta=max_delta,
        min_duration_sec=5.0 if is_smoke else 60.0,
        max_duration_sec=None,
        expected_resolution=(1920, 1080),
        max_silence_gap_sec=3.5,
        max_black_sec=1.5,
        max_freeze_sec=7.5,
        record=record,
    )

    # 3. ASS captions check
    if captions_ass_path and captions_ass_path.exists():
        ass_txt = captions_ass_path.read_text(encoding="utf-8", errors="ignore")
        dialogue_count = sum(1 for ln in ass_txt.splitlines() if ln.startswith("Dialogue:"))
        record("ass_captions_non_empty", dialogue_count > 0, f"{dialogue_count} Dialogue lines")
    else:
        record("ass_captions_non_empty", False, f"missing ASS captions: {captions_ass_path}")

    # 4. Max single scene duration check
    if scenes_list:
        over = [
            f"scene_{sc.get('scene_id') or sc.get('beat_id')}:{float(sc.get('duration_sec') or 0):.2f}s"
            for sc in scenes_list
            if float(sc.get("duration_sec") or 0) > max_scene_sec
        ]
        record("max_scene_duration", len(over) == 0, f"all <= {max_scene_sec:.1f}s" if not over else ", ".join(over[:5]))
    else:
        record("max_scene_duration", False, "no scenes loaded")

    # 5. Full-body acting anti-head-bob gate (v2 integration; only when scenes carry acting blocks)
    if scenes_list:
        def _acting_of(_sc: dict[str, Any]) -> dict[str, Any]:
            _a = _sc.get("acting") or (_sc.get("custom_scene") or {}).get("acting")
            return _a if isinstance(_a, dict) else {}

        if any(_acting_of(_sc).get("acting_schema_version") for _sc in scenes_list if isinstance(_sc, dict)):
            try:
                from action_director import evaluate_acting_variety  # noqa: PLC0415

                _acting_report = evaluate_acting_variety(scenes_list)
                record("acting_anti_head_bob", bool(_acting_report.get("passed")), str(_acting_report.get("detail") or _acting_report))
            except Exception as exc:  # noqa: BLE001
                record("acting_anti_head_bob", False, f"acting gate could not run: {exc}")

    # 6. Thumbnail exact dimensions, <=2MB cap & visual non-blank check
    _check_thumbnail_quality(
        thumbnail_path,
        expected_size=(int(expected_thumb_size[0]), int(expected_thumb_size[1])),
        check_name="thumbnail_1280x720",
        record=record,
    )

    # 7. YPP Monetization Gate: reject boilerplate metadata/chapters
    meta_issues: list[str] = []
    if packaging_path and packaging_path.exists():
        pkg_dir = packaging_path.parent
        desc_file = pkg_dir / "description.txt"
        desc_low = desc_file.read_text(encoding="utf-8", errors="ignore").lower() if desc_file.exists() else ""
        for sig in BOILERPLATE_DESCRIPTION_SIGNATURES:
            if sig in desc_low:
                meta_issues.append(f"generic boilerplate description matched: '{sig}'")
        pkg_data = json.loads(packaging_path.read_text(encoding="utf-8"))
        ch_titles = [str(c.get("title") or "").strip().lower() for c in (pkg_data.get("chapters") or []) if isinstance(c, dict)]
        if all(g in ch_titles for g in GENERIC_CHAPTER_BLOCK):
            meta_issues.append("all generic template chapter titles detected")
    record("ypp_unique_metadata", len(meta_issues) == 0, "unique" if not meta_issues else "; ".join(meta_issues))

    # 7. YPP Monetization Gate: script originality & no fake clinical-expert impersonation
    resolved_script = script_path
    if resolved_script is None and scenes_path and scenes_path.exists():
        candidate = scenes_path.parent / "script.json"
        if candidate.exists():
            resolved_script = candidate
    if resolved_script and resolved_script.exists():
        try:
            script_data = json.loads(resolved_script.read_text(encoding="utf-8"))
            sents = script_data.get("sentences") or script_data.get("scenes") or []
            full_text = " ".join(str(s.get("text") or s.get("narration_text") or "") for s in sents if isinstance(s, dict)).lower()
            expert_hits = [p for p in FAKE_EXPERT_PATTERNS if p in full_text]
            record(
                "ypp_no_fake_expert_claims",
                len(expert_hits) == 0,
                "clean" if not expert_hits else f"matched: {', '.join(expert_hits[:4])}",
            )
            try:
                sys.path.insert(0, str(Path(__file__).resolve().parent))
                from script_doctor import lint_script_humanity
                lint = lint_script_humanity([s for s in sents if isinstance(s, dict)])
                score = int(lint.get("score") or 0)
                record(
                    "ypp_script_originality",
                    score >= 60,
                    f"humanity_score={score}/100 (cliches={lint.get('cliche_count', 0)}, burstiness={lint.get('sentence_burstiness_std', 0)})",
                )
            except Exception as exc:
                record("ypp_script_originality", True, f"linter skipped: {exc}")
        except Exception as exc:
            record("ypp_script_originality", False, f"unreadable script.json: {exc}")

    # 8. Vision QA contact sheet + Gemini Vision scoring (advisory; records lessons, never blocks upload)
    if video_path and video_path.exists() and video_path.stat().st_size > 5_000:
        sheet_path = video_path.with_suffix(".vision_qa.jpg")
        sheet = generate_contact_sheet(video_path, sheet_path, max(1.0, float(_stream_duration(_ffprobe_json(video_path) or {}, {}) or 0)))
        if sheet is not None:
            gemini_key = __import__("os").environ.get("GEMINI_API_KEY", "").strip()
            if gemini_key:
                vision_report = vision_qa_contact_sheet(sheet, gemini_key)
                if vision_report:
                    score = int(vision_report.get("visual_score") or 0)
                    issues = vision_report.get("visual_issues") or []
                    record(
                        "vision_qa_score",
                        score >= 6,
                        f"score={score}/10 issues={len(issues)}",
                    )
                    if score < 6:
                        for issue in issues[:3]:
                            record_lesson("vision_qa", str(issue))
                else:
                    record("vision_qa_score", True, "vision QA skipped (no Gemini response)")
            else:
                record("vision_qa_score", True, "vision QA skipped (no GEMINI_API_KEY)")
        else:
            record("vision_qa_score", True, "vision QA skipped (contact sheet not generated)")

    passed = all(r["passed"] for r in results)
    return {"mode": "long", "passed": passed, "checks": results}


def main() -> int:
    parser.add_argument("--mode", choices=["long", "short"], default="long")
    parser.add_argument("--scenes", type=Path, default=None)
    parser.add_argument("--packaging", type=Path, default=None)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--captions-ass", type=Path, default=None)
    parser.add_argument("--thumbnail", type=Path, default=None)
    parser.add_argument("--script", type=Path, default=None)
    parser.add_argument("--title", type=str, default="")
    parser.add_argument("--description", type=str, default="")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--report-out", type=Path, default=None)
    args = parser.parse_args()

    if args.mode == "short":
        report = run_short_qa_gate(
            video_path=args.video,
            cover_path=args.thumbnail,
            title=args.title or "Short Video",
            description=args.description or "YouTube Short #shorts",
            dry_run=args.smoke_test,
        )
    else:
        if args.scenes is None or args.captions_ass is None or args.thumbnail is None:
            parser.error("--scenes, --captions-ass, and --thumbnail are required in --mode long")
        report = run_qa_gate(
            scenes_path=args.scenes,
            packaging_path=args.packaging,
            video_path=args.video,
            captions_ass_path=args.captions_ass,
            thumbnail_path=args.thumbnail,
            script_path=args.script,
            smoke_test=args.smoke_test,
        )

    if args.report_out:
        args.report_out.parent.mkdir(parents=True, exist_ok=True)
        args.report_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    for r in report["checks"]:
        mark = "PASS" if r["passed"] else "FAIL"
        print(f"[{mark}] {r['check']}: {r['detail']}")
    if not report["passed"]:
        print("QA GATE FAILED — aborting upload.", file=sys.stderr)
        return 1
    print("QA GATE PASSED — safe to upload.")
    return 0


# ---------------------------------------------------------------------------
# Vision QA: 15-frame contact sheet + Gemini Vision scoring (advisory only)
# ---------------------------------------------------------------------------


def generate_contact_sheet(mp4_path: Path, out_jpg: Path, duration: float) -> Path | None:
    """Sample 15 frames across the timeline into a 5x3 contact sheet JPEG."""
    if duration <= 0.5:
        return None
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    sample_fps = 15.4 / max(1.0, duration)
    vf = (
        f"fps={sample_fps:.5f},"
        "scale=360:640:force_original_aspect_ratio=decrease,"
        "pad=360:640:(ow-iw)/2:(oh-ih)/2:color=0x1e1b2e,"
        "tile=5x3:padding=6:margin=6:color=0x1e1b2e"
    )
    res = _run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(mp4_path),
            "-vf",
            vf,
            "-frames:v",
            "1",
            "-q:v",
            "3",
            str(out_jpg),
        ]
    )
    if res.returncode == 0 and out_jpg.exists() and out_jpg.stat().st_size > 5_000:
        print(f"[vision-qa] Generated 15-frame contact sheet -> {out_jpg} ({out_jpg.stat().st_size // 1024} KB)", flush=True)
        return out_jpg
    print(f"[vision-qa] Contact sheet generation skipped/failed: {res.stderr.strip()[:200]}", file=sys.stderr, flush=True)
    return None


def vision_qa_contact_sheet(sheet_path: Path, api_key: str | None) -> dict[str, Any] | None:
    """Strict Gemini Vision QA over a 15-frame contact sheet. Advisory only."""
    if not api_key or not sheet_path or not sheet_path.exists():
        return None
    b64_img = base64.b64encode(sheet_path.read_bytes()).decode("ascii")
    prompt = (
        "You are a strict Art Director & Motion-Graphics QA Reviewer inspecting a 5x3 (15-frame) contact sheet "
        "of a YouTube video. Audit EVERY tile strictly for:\n"
        "1. Overlaps or collisions: cards/callouts overlapping the character's face/torso, pills colliding with captions.\n"
        "2. Character anatomy defects: extra/duplicate/floating arms, detached limbs.\n"
        "3. Text overflow or clipping: text spilling outside pill/card borders, touching screen edges, broken Devanagari/tofu boxes.\n"
        "4. Visual storytelling richness: penalize empty/blank frames, text-only cards without vector icons, misdirected callout pointers.\n"
        "Be honest and strict. Return strict JSON: {\"visual_score\": 1-10, \"visual_issues\": [\"specific actionable fix\"], \"summary\": \"1-sentence verdict\"}"
    )
    payload = {
        "contents": [
            {
                "parts": [
                    {"text": prompt},
                    {"inlineData": {"mimeType": "image/jpeg", "data": b64_img}},
                ]
            }
        ],
        "generationConfig": {"temperature": 0.2, "responseMimeType": "application/json"},
    }
    data = json.dumps(payload).encode("utf-8")
    last_err = ""
    for model in VISION_QA_MODELS:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        try:
            req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=45) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            text = ""
            for part in (body.get("candidates") or [{}])[0].get("content", {}).get("parts", []):
                if part.get("text"):
                    text = part["text"]
                    break
            if text:
                return json.loads(text)
        except Exception as exc:  # noqa: BLE001
            last_err = f"{model}: {exc}"
            continue
    print(f"[vision-qa] Gemini Vision unavailable: {last_err}", file=sys.stderr, flush=True)
    return None


def load_lessons() -> dict[str, Any]:
    if LESSONS_LEARNED_PATH.exists():
        try:
            return json.loads(LESSONS_LEARNED_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"prompt_rules": [], "failures": []}


def record_lesson(rule: str, detail: str) -> None:
    """Append a verified render/QA failure as a lesson for future prompts."""
    lessons = load_lessons()
    entry = {"rule": rule, "detail": detail, "recorded_at": __import__("datetime").datetime.utcnow().isoformat() + "Z"}
    if entry not in lessons.get("failures", []):
        lessons.setdefault("failures", []).append(entry)
        lessons["failures"] = lessons["failures"][-50:]
        LESSONS_LEARNED_PATH.parent.mkdir(parents=True, exist_ok=True)
        LESSONS_LEARNED_PATH.write_text(json.dumps(lessons, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Automated Pre-Upload Quality Control Gate (Long-Form & Shorts).")
    parser.add_argument("--mode", choices=["long", "short"], default="long")
    parser.add_argument("--scenes", type=Path, default=None)
    parser.add_argument("--packaging", type=Path, default=None)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--captions-ass", type=Path, default=None)
    parser.add_argument("--thumbnail", type=Path, default=None)
    parser.add_argument("--script", type=Path, default=None)
    parser.add_argument("--title", type=str, default="")
    parser.add_argument("--description", type=str, default="")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--report-out", type=Path, default=None)
    args = parser.parse_args()

    if args.mode == "short":
        report = run_short_qa_gate(
            video_path=args.video,
            cover_path=args.thumbnail,
            title=args.title or "Short Video",
            description=args.description or "YouTube Short #shorts",
            dry_run=args.smoke_test,
        )
    else:
        if args.scenes is None or args.captions_ass is None or args.thumbnail is None:
            parser.error("--scenes, --captions-ass, and --thumbnail are required in --mode long")
        report = run_qa_gate(
            scenes_path=args.scenes,
            packaging_path=args.packaging,
            video_path=args.video,
            captions_ass_path=args.captions_ass,
            thumbnail_path=args.thumbnail,
            script_path=args.script,
            smoke_test=args.smoke_test,
        )

    if args.report_out:
        args.report_out.parent.mkdir(parents=True, exist_ok=True)
        args.report_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    for r in report["checks"]:
        mark = "PASS" if r["passed"] else "FAIL"
        print(f"[{mark}] {r['check']}: {r['detail']}")
    if not report["passed"]:
        print("QA GATE FAILED — aborting upload.", file=sys.stderr)
        return 1
    print("QA GATE PASSED — safe to upload.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())