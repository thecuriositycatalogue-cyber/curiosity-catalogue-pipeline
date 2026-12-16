#!/usr/bin/env python3
"""Analyze reference videos, frames, and audio to calibrate STYLE_PROFILE.json."""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import statistics
import subprocess
import wave
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg"}
TRANSCRIPT_EXTS = {".srt", ".vtt", ".txt"}

DEFAULT_PROFILE_PATH = Path.home() / "youtube-channel/reference/STYLE_PROFILE.json"
DEFAULT_REF_DIR = Path.home() / "youtube-channel/reference"


def run_cmd(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    """Run a subprocess command and return completed output without raising on nonzero."""
    return subprocess.run(cmd, capture_output=True, text=True, check=False)


def rgb_to_hex(rgb: tuple[int, int, int] | list[int]) -> str:
    """Convert an RGB triplet to uppercase #RRGGBB hex string."""
    r, g, b = (max(0, min(255, int(c))) for c in rgb[:3])
    return f"#{r:02X}{g:02X}{b:02X}"


def quantize_rgb(arr: np.ndarray, step: int = 8) -> np.ndarray:
    """Quantize RGB pixel values around bin centers to reduce compression noise."""
    return np.clip(np.rint(arr.astype(np.float32) / step) * step, 0, 255).astype(np.uint8)


def find_media_files(ref_dir: Path) -> dict[str, list[Path]]:
    """Discover reference videos, frames, audio, and transcript files."""
    videos_dir = ref_dir / "videos"
    frames_dir = ref_dir / "frames"
    audio_dir = ref_dir / "audio"

    def collect(root: Path, exts: set[str]) -> list[Path]:
        if not root.exists():
            return []
        return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in exts)

    transcripts = sorted(
        p
        for sub in (ref_dir, videos_dir, audio_dir)
        if sub.exists()
        for p in sub.rglob("*")
        if p.is_file() and p.suffix.lower() in TRANSCRIPT_EXTS
    )
    return {
        "videos": collect(videos_dir, VIDEO_EXTS),
        "frames": collect(frames_dir, IMAGE_EXTS),
        "audio": collect(audio_dir, AUDIO_EXTS),
        "transcripts": transcripts,
    }


def probe_video(video_path: Path) -> dict[str, Any]:
    """Extract resolution, fps, and duration from a video file using ffprobe."""
    if not shutil.which("ffprobe"):
        return {}
    res = run_cmd([
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,r_frame_rate:format=duration",
        "-of",
        "json",
        str(video_path),
    ])
    if res.returncode != 0 or not res.stdout.strip():
        return {}
    try:
        data = json.loads(res.stdout)
    except json.JSONDecodeError:
        return {}

    stream = (data.get("streams") or [{}])[0]
    fmt = data.get("format") or {}
    fps_raw = stream.get("r_frame_rate", "30/1")
    num, _, den = fps_raw.partition("/")
    fps = round(float(num) / float(den), 2) if den and float(den) != 0 else float(num or 30)
    duration = float(fmt["duration"]) if fmt.get("duration") else None
    return {
        "width": stream.get("width"),
        "height": stream.get("height"),
        "fps": fps,
        "duration_sec": round(duration, 2) if duration is not None else None,
    }


def extract_from_video(video_path: Path, frames_dir: Path, audio_dir: Path) -> list[float]:
    """Extract sample frames, audio WAV, and scene-cut timestamps from a video."""
    if not shutil.which("ffmpeg"):
        return []

    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", video_path.stem).strip("_") or "ref"
    existing_frames = sorted(frames_dir.glob(f"{stem}_frame_*.png"))
    if not existing_frames:
        frames_dir.mkdir(parents=True, exist_ok=True)
        run_cmd([
            "ffmpeg",
            "-y",
            "-i",
            str(video_path),
            "-vf",
            "fps=1,scale=960:-1",
            str(frames_dir / f"{stem}_frame_%04d.png"),
        ])

    wav_path = audio_dir / f"{stem}_extracted.wav"
    if not wav_path.exists():
        audio_dir.mkdir(parents=True, exist_ok=True)
        run_cmd([
            "ffmpeg",
            "-y",
            "-i",
            str(video_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            str(wav_path),
        ])

    scene_res = run_cmd([
        "ffmpeg",
        "-i",
        str(video_path),
        "-vf",
        "select='gt(scene,0.22)',showinfo",
        "-f",
        "null",
        "-",
    ])
    pts_times = [float(m.group(1)) for m in re.finditer(r"pts_time:([0-9]+(?:\.[0-9]+)?)", scene_res.stderr)]
    return pts_times


def detect_ground_strip(arr: np.ndarray) -> tuple[int, str] | None:
    """Detect a solid horizontal bottom ground strip in an RGB frame array."""
    height, width, _ = arr.shape
    bottom_limit = int(height * 0.65)
    row_stds = np.std(arr[bottom_limit:], axis=(1, 2))
    # Walk upward from bottom row while rows remain nearly uniform or bordered by ink line.
    strip_rows = 0
    for idx in range(len(row_stds) - 1, -1, -1):
        if row_stds[idx] < 18.0:
            strip_rows += 1
        else:
            break
    if strip_rows < max(8, int(height * 0.03)) or strip_rows > int(height * 0.35):
        return None
    strip_region = arr[height - strip_rows : height - max(1, strip_rows // 6), width // 4 : (3 * width) // 4]
    median_rgb = np.median(strip_region.reshape(-1, 3), axis=0)
    return strip_rows, rgb_to_hex(median_rgb)


def estimate_stroke_thickness(gray: np.ndarray) -> float | None:
    """Estimate median horizontal/vertical run-length of dark ink strokes."""
    ink = gray < 60
    if int(np.sum(ink)) < 20:
        return None
    run_lengths: list[int] = []
    # Sample every 4th row to stay lightweight on memory and CPU.
    for row in ink[::4]:
        padded = np.concatenate(([False], row, [False]))
        diffs = np.diff(padded.astype(np.int8))
        starts = np.where(diffs == 1)[0]
        ends = np.where(diffs == -1)[0]
        for length in (ends - starts):
            if 1 <= length <= 24:
                run_lengths.append(int(length))
    return round(float(statistics.median(run_lengths)), 2) if run_lengths else None


def estimate_character_head_body_ratio(gray: np.ndarray, bg_luma: float) -> float | None:
    """Estimate rough head-to-body vertical proportion from foreground ink bounding profile."""
    fg = (bg_luma - gray) > 45 if bg_luma > 128 else (gray - bg_luma) > 45
    ys, xs = np.where(fg)
    if len(ys) < 120:
        return None
    y_min, y_max = int(ys.min()), int(ys.max())
    total_h = y_max - y_min + 1
    if total_h < 40:
        return None
    # Inspect upper 45% width profile for a neck constriction between head and torso.
    upper_end = y_min + int(total_h * 0.45)
    row_widths = np.array([
        int(np.where(fg[y])[0].max() - np.where(fg[y])[0].min() + 1) if np.any(fg[y]) else 0
        for y in range(y_min, upper_end)
    ])
    if len(row_widths) < 10 or row_widths.max() == 0:
        return None
    search_start = max(3, len(row_widths) // 4)
    neck_offset = search_start + int(np.argmin(row_widths[search_start:]))
    head_h = max(1, neck_offset)
    body_h = max(1, total_h - head_h)
    ratio = head_h / body_h
    if 0.12 <= ratio <= 0.85:
        return round(ratio, 2)
    return None


def analyze_frames(frame_paths: list[Path], target_height: int = 1080) -> dict[str, Any]:
    """Extract color palette, ground strip, stroke thickness, and layout metrics from frames."""
    if not frame_paths:
        return {}

    sampled = frame_paths[: min(len(frame_paths), 60)]
    bg_counter: Counter[str] = Counter()
    accent_counter: Counter[str] = Counter()
    ink_counter: Counter[str] = Counter()
    ground_heights: list[int] = []
    ground_colors: Counter[str] = Counter()
    stroke_widths: list[float] = []
    head_body_ratios: list[float] = []
    frame_diffs: list[float] = []
    prev_thumb: np.ndarray | None = None

    for path in sampled:
        with Image.open(path) as img:
            rgb_img = img.convert("RGB")
            orig_w, orig_h = rgb_img.size
            scale = target_height / orig_h if orig_h else 1.0
            arr = np.asarray(rgb_img)

        q = quantize_rgb(arr, step=8)
        pixels = q.reshape(-1, 3)
        # Background: dominant color in outer top/side border band, refined by exact raw median.
        raw_border = np.vstack([
            arr[: max(4, orig_h // 12), :, :].reshape(-1, 3),
            arr[:, : max(4, orig_w // 12), :].reshape(-1, 3),
        ])[::4]
        q_border = quantize_rgb(raw_border, step=8)
        border_tuples = [tuple(int(c) for c in row) for row in q_border]
        if border_tuples:
            mode_q = Counter(border_tuples).most_common(1)[0][0]
            near = np.all(np.abs(raw_border.astype(np.int16) - np.array(mode_q, dtype=np.int16)) <= 8, axis=1)
            bg_rgb = tuple(int(c) for c in np.median(raw_border[near], axis=0)) if np.any(near) else mode_q
            bg_counter[rgb_to_hex(bg_rgb)] += 1
        else:
            bg_rgb = (255, 255, 255)

        gray = np.dot(arr[..., :3], [0.299, 0.587, 0.114])
        ink_mask = gray < 48
        if np.any(ink_mask):
            ink_rgb = np.median(arr[ink_mask], axis=0)
            ink_counter[rgb_to_hex(ink_rgb)] += 1

        stroke = estimate_stroke_thickness(gray)
        if stroke is not None:
            stroke_widths.append(round(stroke * scale, 2))

        ground = detect_ground_strip(arr)
        if ground is not None:
            g_rows, g_hex = ground
            ground_heights.append(round(g_rows * scale))
            ground_colors[g_hex] += 1

        hb_ratio = estimate_character_head_body_ratio(gray, float(np.mean(bg_rgb)))
        if hb_ratio is not None:
            head_body_ratios.append(hb_ratio)

        # High-saturation accent colors (e.g., red/blue/yellow marker callouts).
        max_c = pixels.max(axis=1).astype(np.int16)
        min_c = pixels.min(axis=1).astype(np.int16)
        sat_mask = (max_c - min_c) > 70
        if np.any(sat_mask):
            sat_pixels = pixels[sat_mask][::8]
            for px in sat_pixels:
                accent_counter[rgb_to_hex(px)] += 1

        thumb = np.asarray(Image.fromarray(arr).resize((96, 54)), dtype=np.float32)
        if prev_thumb is not None:
            frame_diffs.append(float(np.mean(np.abs(thumb - prev_thumb))))
        prev_thumb = thumb

    bg_primary = bg_counter.most_common(1)[0][0] if bg_counter else "#FFFFFF"
    bg_secondary = [c for c, _ in bg_counter.most_common(4) if c != bg_primary]
    ground_hex = ground_colors.most_common(1)[0][0] if ground_colors else None
    accents = [c for c, _ in accent_counter.most_common(6) if c not in {bg_primary, ground_hex}]

    return {
        "frames_analyzed": len(sampled),
        "background_hex": bg_primary,
        "secondary_backgrounds": bg_secondary[:3],
        "ground_strip_height_px": int(statistics.median(ground_heights)) if ground_heights else None,
        "ground_strip_color": ground_hex,
        "ink_hex": ink_counter.most_common(1)[0][0] if ink_counter else "#000000",
        "stroke_thickness_px": round(float(statistics.median(stroke_widths)), 2) if stroke_widths else None,
        "character_head_to_body_ratio": round(float(statistics.median(head_body_ratios)), 2) if head_body_ratios else None,
        "callout_accent_colors": accents[:4],
        "estimated_scene_change_ratio": round(sum(1 for d in frame_diffs if d > 18.0) / max(1, len(frame_diffs)), 3)
        if frame_diffs
        else None,
    }


def ensure_mono_wav(audio_path: Path, scratch_dir: Path) -> Path | None:
    """Convert any audio file to 16kHz mono PCM WAV for analysis."""
    if audio_path.suffix.lower() == ".wav":
        return audio_path
    if not shutil.which("ffmpeg"):
        return None
    scratch_dir.mkdir(parents=True, exist_ok=True)
    out_wav = scratch_dir / f"{audio_path.stem}_16k.wav"
    res = run_cmd([
        "ffmpeg",
        "-y",
        "-i",
        str(audio_path),
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        str(out_wav),
    ])
    return out_wav if res.returncode == 0 and out_wav.exists() else None


def estimate_f0_range(samples: np.ndarray, sample_rate: int, frame_ms: int = 30) -> tuple[float, float] | None:
    """Estimate voiced fundamental frequency (10th-90th percentile Hz) via autocorrelation."""
    frame_len = int(sample_rate * frame_ms / 1000)
    if len(samples) < frame_len * 2:
        return None
    min_lag = max(1, int(sample_rate / 320))
    max_lag = min(frame_len - 1, int(sample_rate / 70))
    rms_thresh = float(np.percentile(np.abs(samples), 65)) * 0.5
    pitches: list[float] = []

    for start in range(0, len(samples) - frame_len, frame_len):
        frame = samples[start : start + frame_len]
        if float(np.sqrt(np.mean(frame ** 2))) < max(0.01, rms_thresh):
            continue
        frame = frame - np.mean(frame)
        acf = np.correlate(frame, frame, mode="full")[frame_len - 1 :]
        if acf[0] <= 0:
            continue
        segment = acf[min_lag:max_lag]
        if len(segment) == 0:
            continue
        peak_idx = int(np.argmax(segment)) + min_lag
        if acf[peak_idx] / acf[0] > 0.35:
            pitches.append(sample_rate / peak_idx)

    if len(pitches) < 5:
        return None
    return round(float(np.percentile(pitches, 10)), 1), round(float(np.percentile(pitches, 90)), 1)


def analyze_audio_file(audio_path: Path, scratch_dir: Path) -> dict[str, Any]:
    """Measure loudness, inter-sentence pauses, pitch range, and estimated bed dB."""
    stats: dict[str, Any] = {}
    if shutil.which("ffmpeg"):
        lufs_res = run_cmd([
            "ffmpeg",
            "-i",
            str(audio_path),
            "-af",
            "ebur128,silencedetect=noise=-32dB:d=0.22",
            "-f",
            "null",
            "-",
        ])
        lufs_match = re.findall(r"I:\s*(-?[0-9]+(?:\.[0-9]+)?)\s*LUFS", lufs_res.stderr)
        if lufs_match:
            stats["loudness_lufs"] = float(lufs_match[-1])

        sil_durations = [float(m.group(1)) for m in re.finditer(r"silence_duration:\s*([0-9]+(?:\.[0-9]+)?)", lufs_res.stderr)]
        # Filter typical sentence pauses (0.22s - 2.5s) from long intro/outro gaps.
        sentence_pauses = [d for d in sil_durations if 0.22 <= d <= 2.5]
        if sentence_pauses:
            stats["pause_duration_mean_sec"] = round(float(statistics.mean(sentence_pauses)), 3)
            stats["pause_duration_median_sec"] = round(float(statistics.median(sentence_pauses)), 3)

    wav_path = ensure_mono_wav(audio_path, scratch_dir)
    if wav_path and wav_path.exists():
        with wave.open(str(wav_path), "rb") as wf:
            sr = wf.getframerate()
            raw = wf.readframes(wf.getnframes())
            n_ch = wf.getnchannels()
        samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        if n_ch > 1:
            samples = samples.reshape(-1, n_ch).mean(axis=1)
        if len(samples) > sr:
            win = int(sr * 0.05)
            trimmed = samples[: (len(samples) // win) * win].reshape(-1, win)
            win_rms = np.sqrt(np.mean(trimmed ** 2, axis=1)) + 1e-9
            win_db = 20.0 * np.log10(win_rms)
            speech_db = float(np.percentile(win_db, 80))
            bed_db = float(np.percentile(win_db, 15))
            if bed_db > -75.0:
                stats["estimated_music_bed_db"] = round(bed_db, 1)
                stats["speech_to_bed_gap_db"] = round(speech_db - bed_db, 1)

            f0 = estimate_f0_range(samples, sr)
            if f0:
                stats["vocal_pitch_range_hz"] = {"p10": f0[0], "p90": f0[1]}

            # Approximate speech syllables via positive energy bursts when no transcript exists.
            active = win_db > (speech_db - 14.0)
            bursts = int(np.sum(np.diff(active.astype(np.int8)) == 1))
            active_sec = float(np.sum(active)) * 0.05
            total_sec = len(samples) / sr
            if total_sec > 5.0 and active_sec > 1.0:
                est_words = bursts * 0.65
                stats["estimated_wpm_from_audio"] = round((est_words / total_sec) * 60.0, 1)

    return stats


def parse_transcript_metrics(transcript_paths: list[Path], total_duration_sec: float | None) -> dict[str, Any]:
    """Extract exact WPM, hook length, and curiosity loop cadence from SRT/VTT/TXT."""
    if not transcript_paths:
        return {}
    text = transcript_paths[0].read_text(encoding="utf-8", errors="ignore")
    # Strip SRT/VTT timestamps and sequence numbers.
    clean_lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip()
        and not line.strip().isdigit()
        and "-->" not in line
        and not line.strip().upper().startswith("WEBVTT")
    ]
    joined = " ".join(clean_lines)
    words = re.findall(r"[A-Za-z0-9']+", joined)
    questions = joined.count("?")
    metrics: dict[str, Any] = {
        "transcript_word_count": len(words),
        "question_count": questions,
    }
    if total_duration_sec and total_duration_sec > 0 and words:
        metrics["measured_wpm"] = round((len(words) / total_duration_sec) * 60.0, 1)
    if questions > 0 and total_duration_sec and total_duration_sec > 0:
        metrics["curiosity_loop_avg_spacing_sec"] = round(total_duration_sec / questions, 1)
    return metrics


def analyze_reference_dir(ref_dir: Path, profile_path: Path) -> dict[str, Any]:
    """Run full visual, audio, and storytelling calibration into STYLE_PROFILE.json."""
    existing: dict[str, Any] = {}
    if profile_path.exists():
        try:
            existing = json.loads(profile_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            existing = {}

    media = find_media_files(ref_dir)
    if not any(media.values()):
        existing["status"] = "no_reference_files_using_zenn_defaults"
        profile_path.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")
        return existing

    frames_dir = ref_dir / "frames"
    audio_dir = ref_dir / "audio"
    scratch_dir = ref_dir / ".analysis_tmp"

    video_meta: list[dict[str, Any]] = []
    all_cuts: list[float] = []
    total_duration = 0.0

    for vid in media["videos"]:
        meta = probe_video(vid)
        if meta:
            video_meta.append({"file": vid.name, **meta})
            if meta.get("duration_sec"):
                total_duration += float(meta["duration_sec"])
        cuts = extract_from_video(vid, frames_dir, audio_dir)
        if len(cuts) >= 2:
            diffs = [cuts[i + 1] - cuts[i] for i in range(len(cuts) - 1) if 0.3 <= (cuts[i + 1] - cuts[i]) <= 20.0]
            all_cuts.extend(diffs)

    # Re-scan frames/audio after extraction.
    media = find_media_files(ref_dir)
    target_h = int((video_meta[0].get("height") or 1080)) if video_meta else 1080
    visual = analyze_frames(media["frames"], target_height=target_h)

    audio_stats_list = [analyze_audio_file(a, scratch_dir) for a in media["audio"][:5]]
    shutil.rmtree(scratch_dir, ignore_errors=True)

    avg_shot = round(float(statistics.mean(all_cuts)), 2) if all_cuts else None
    transcript_metrics = parse_transcript_metrics(media["transcripts"], total_duration or None)

    def avg_key(items: list[dict[str, Any]], key: str) -> float | None:
        vals = [float(item[key]) for item in items if isinstance(item.get(key), (int, float))]
        return round(float(statistics.mean(vals)), 2) if vals else None

    pitch_ranges = [item["vocal_pitch_range_hz"] for item in audio_stats_list if "vocal_pitch_range_hz" in item]
    pitch_summary = (
        {
            "min_hz": round(min(p["p10"] for p in pitch_ranges), 1),
            "max_hz": round(max(p["p90"] for p in pitch_ranges), 1),
        }
        if pitch_ranges
        else None
    )

    measured_wpm = transcript_metrics.get("measured_wpm") or avg_key(audio_stats_list, "estimated_wpm_from_audio")

    profile = dict(existing)
    profile.update({
        "channel": existing.get("channel", "Zenn"),
        "format": "long-form",
        "aspect_ratio": "16:9",
        "resolution": {
            "width": int((video_meta[0].get("width") or 1920)) if video_meta else 1920,
            "height": target_h,
        },
        "fps": (video_meta[0].get("fps") or 30) if video_meta else existing.get("fps", 30),
        "status": "calibrated_from_reference",
        "reference_sources": {
            "videos": [p.name for p in media["videos"]],
            "frame_count": len(media["frames"]),
            "audio_files": [p.name for p in media["audio"]],
            "transcripts": [p.name for p in media["transcripts"]],
        },
        "visual_style": {
            **existing.get("visual_style", {}),
            "color_palette": {
                "background": visual.get("background_hex", "#FFFFFF"),
                "secondary_backgrounds": visual.get("secondary_backgrounds", []),
                "ground_strip_color": visual.get("ground_strip_color"),
                "ink_outline": visual.get("ink_hex", "#000000"),
                "accent": visual.get("callout_accent_colors", ["#E53935", "#000000"]),
            },
            "layout_and_composition": {
                "ground_strip_height_px": visual.get("ground_strip_height_px"),
                "stroke_thickness_px": visual.get("stroke_thickness_px"),
                "character_head_to_body_ratio": visual.get("character_head_to_body_ratio"),
                "visual_motifs": existing.get("visual_style", {}).get("layout_and_composition", {}).get("visual_motifs", []),
            },
        },
        "motion_and_pacing": {
            **existing.get("motion_and_pacing", {}),
            "average_shot_duration_sec": avg_shot,
            "estimated_scene_change_ratio": visual.get("estimated_scene_change_ratio"),
        },
        "audio_and_voice": {
            **existing.get("audio_and_voice", {}),
            "speaking_pace_wpm": measured_wpm,
            "wpm_source": "transcript" if "measured_wpm" in transcript_metrics else "audio_envelope_estimate",
            "pause_duration_mean_sec": avg_key(audio_stats_list, "pause_duration_mean_sec"),
            "pause_duration_median_sec": avg_key(audio_stats_list, "pause_duration_median_sec"),
            "vocal_pitch_range_hz": pitch_summary,
            "loudness_lufs": avg_key(audio_stats_list, "loudness_lufs"),
            "music_bed_db": avg_key(audio_stats_list, "estimated_music_bed_db"),
            "speech_to_bed_gap_db": avg_key(audio_stats_list, "speech_to_bed_gap_db"),
        },
        "narrative_structure": {
            **existing.get("narrative_structure", {}),
            "transcript_word_count": transcript_metrics.get("transcript_word_count"),
            "curiosity_loop_avg_spacing_sec": transcript_metrics.get("curiosity_loop_avg_spacing_sec"),
        },
    })

    profile_path.parent.mkdir(parents=True, exist_ok=True)
    profile_path.write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")
    return profile


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate STYLE_PROFILE.json from reference clips, frames, and audio.")
    parser.add_argument("--ref-dir", type=Path, default=DEFAULT_REF_DIR, help="Path to reference directory")
    parser.add_argument("--out", type=Path, default=DEFAULT_PROFILE_PATH, help="Output STYLE_PROFILE.json path")
    args = parser.parse_args()

    profile = analyze_reference_dir(args.ref_dir, args.out)
    print(json.dumps({
        "status": profile.get("status"),
        "output": str(args.out),
        "sources": profile.get("reference_sources"),
        "visual": profile.get("visual_style", {}).get("color_palette"),
        "layout": profile.get("visual_style", {}).get("layout_and_composition"),
        "average_shot_duration_sec": profile.get("motion_and_pacing", {}).get("average_shot_duration_sec"),
        "audio": profile.get("audio_and_voice"),
    }, indent=2))


if __name__ == "__main__":
    main()
