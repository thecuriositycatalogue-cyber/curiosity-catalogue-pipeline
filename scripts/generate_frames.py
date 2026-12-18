#!/usr/bin/env python3
"""Generate 16:9 stickman body illustration PNGs via Pollinations.ai.

Reads projects/<slug>/scenes_prompts.json (or auto-generates it from beats.json
when missing), prepends the locked visual-bible prefix, and downloads 16:9 PNGs
with retry/backoff to projects/<slug>/frames/scene_XX.png without overwriting
any existing frame (so Colab-generated PNGs are always preserved).
"""

from __future__ import annotations

import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import random
import re
import shutil
import sys
import time
from typing import Any
from urllib import error as urllib_error
from urllib import parse as urllib_parse
from urllib import request as urllib_request

from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
BASE_DIR = SCRIPT_DIR.parent
POLLINATIONS_BASE_URL = "https://image.pollinations.ai/prompt/"

DEFAULT_SEED = 42
DEFAULT_WIDTH = 1280
DEFAULT_HEIGHT = 720
DEFAULT_MODEL = "flux"
DEFAULT_MAX_RETRIES = 2
DEFAULT_TIMEOUT_SEC = 25.0
DEFAULT_BASE_BACKOFF_SEC = 2.0
DEFAULT_REQUEST_DELAY_SEC = 0.5

VISUAL_BIBLE_BASE = (
    "flat 2D thick black outline stickman comic, perfect white circle head, "
    "no neck, solid flat muted colors, zero gradients/shading"
)
VISUAL_BIBLE_LIGHT_BG = "clean warm off-white #FAF6EE background, no text"
VISUAL_BIBLE_DARK_BG = "moody dark #152238 background, no text"
VISUAL_BIBLE_SUFFIX = "editorial minimalist vector explainer style, no watermark"
TARGET_ASPECT_RATIO = 16.0 / 9.0
MAX_ASPECT_DEVIATION = 0.25

RETRIABLE_HTTP_CODES = {408, 425, 429, 500, 502, 503, 504}


def build_visual_prompt(scene_prompt: str, bg_mode: str = "light") -> str:
    """Prepend the locked visual-bible prefix (light #FAF6EE or dark #152238 background)."""
    mode = bg_mode.strip().lower()
    bg_phrase = VISUAL_BIBLE_DARK_BG if mode in {"dark", "navy", "night", "moody"} else VISUAL_BIBLE_LIGHT_BG
    prefix = f"{VISUAL_BIBLE_BASE}, {bg_phrase}"
    cleaned = scene_prompt.strip()
    if cleaned.lower().startswith(VISUAL_BIBLE_BASE.lower()):
        return cleaned
    parts = [prefix]
    if cleaned:
        parts.append(cleaned)
    parts.append(VISUAL_BIBLE_SUFFIX)
    return ", ".join(parts)


def build_pollinations_url(
    full_prompt: str,
    *,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    seed: int = DEFAULT_SEED,
    model: str = DEFAULT_MODEL,
) -> str:
    """Construct a Pollinations.ai image URL with fixed seed and 16:9 dimensions."""
    encoded_prompt = urllib_parse.quote(full_prompt, safe="")
    query = urllib_parse.urlencode(
        {
            "width": width,
            "height": height,
            "seed": seed,
            "model": model,
            "nologo": "true",
        }
    )
    return f"{POLLINATIONS_BASE_URL}{encoded_prompt}?{query}"


def _infer_bg_mode(beat: dict[str, Any]) -> str:
    stage = str(beat.get("stage") or "").lower()
    text = f"{beat.get('prop_type', '')} {beat.get('text', '')}".lower()
    if "navy" in stage or "dark" in stage or "night" in stage or any(k in text for k in ("2am", "3am", "midnight", "shadow monster")):
        return "dark"
    return "light"


def _describe_beat_scene(beat: dict[str, Any]) -> str:
    action = str(beat.get("action") or beat.get("pose") or "explaining").replace("_", " ")
    prop = str(beat.get("prop_type") or "").replace("_", " ").strip()
    label = str(beat.get("label") or "").strip()
    text = re.sub(r"\s+", " ", str(beat.get("text") or "")).strip()
    snippet = text[:140].rstrip(" ,.;:")

    bits = [f"expressive stickman {action}"]
    if prop:
        bits.append(f"simple flat prop: {prop}")
    if label:
        bits.append(f"visual concept: {label}")
    if snippet:
        bits.append(f"scene depicting: {snippet}")
    return ", ".join(bits)


def format_scene_filename(scene_id: int) -> str:
    """Return scene_XX.png (zero-padded to at least 2 digits)."""
    return f"scene_{scene_id:02d}.png"


def generate_prompts_from_beats(beats: list[dict[str, Any]], seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Generate a reproducible scenes_prompts.json payload from project beats."""
    scenes: list[dict[str, Any]] = []
    for idx, beat in enumerate(beats, start=1):
        beat_id = int(beat.get("beat_id") or idx)
        bg_mode = _infer_bg_mode(beat)
        raw_prompt = _describe_beat_scene(beat)
        scenes.append(
            {
                "scene_id": beat_id,
                "beat_id": beat_id,
                "filename": format_scene_filename(beat_id),
                "bg": bg_mode,
                "prompt": raw_prompt,
            }
        )
    return {
        "style_lock": VISUAL_BIBLE_BASE,
        "light_background": VISUAL_BIBLE_LIGHT_BG,
        "dark_background": VISUAL_BIBLE_DARK_BG,
        "seed": seed,
        "scenes": scenes,
    }


def _normalize_scene_entries(raw: Any) -> tuple[list[dict[str, Any]], int | None]:
    """Normalize scenes_prompts.json (dict with 'scenes' or list) into canonical scene dicts."""
    file_seed: int | None = None
    items: list[Any]
    if isinstance(raw, dict):
        if raw.get("seed") is not None:
            file_seed = int(raw["seed"])
        items = list(raw.get("scenes") or raw.get("prompts") or [])
    elif isinstance(raw, list):
        items = list(raw)
    else:
        raise ValueError("scenes_prompts.json must be a JSON object or array.")

    entries: list[dict[str, Any]] = []
    for idx, item in enumerate(items, start=1):
        if isinstance(item, str):
            entries.append(
                {
                    "scene_id": idx,
                    "beat_id": idx,
                    "filename": format_scene_filename(idx),
                    "bg": "light",
                    "prompt": item.strip(),
                }
            )
        elif isinstance(item, dict):
            scene_id = int(item.get("scene_id") or item.get("beat_id") or idx)
            filename = str(item.get("filename") or format_scene_filename(scene_id))
            bg_mode = str(item.get("bg") or item.get("background") or "light").strip().lower()
            prompt = str(item.get("prompt") or item.get("description") or "").strip()
            entry: dict[str, Any] = {
                "scene_id": scene_id,
                "beat_id": int(item.get("beat_id") or scene_id),
                "filename": filename,
                "bg": "dark" if bg_mode in {"dark", "navy", "night", "moody"} else "light",
                "prompt": prompt,
            }
            if isinstance(item.get("beat_ids"), list):
                entry["beat_ids"] = [int(b) for b in item["beat_ids"]]
            entries.append(entry)
    return entries, file_seed


def load_or_create_scene_prompts(
    project_dir: Path,
    *,
    seed: int = DEFAULT_SEED,
    write_missing: bool = True,
) -> tuple[list[dict[str, Any]], int, Path]:
    """Load scenes_prompts.json or generate it from beats.json (fallback: script.json)."""
    prompts_path = project_dir / "scenes_prompts.json"
    if prompts_path.exists():
        raw = json.loads(prompts_path.read_text(encoding="utf-8"))
        entries, file_seed = _normalize_scene_entries(raw)
        return entries, (file_seed if file_seed is not None else seed), prompts_path

    beats_path = project_dir / "beats.json"
    script_path = project_dir / "script.json"
    source_path = beats_path if beats_path.exists() else script_path
    if not source_path.exists():
        raise FileNotFoundError(
            f"Missing scenes_prompts.json, beats.json, and script.json in {project_dir}"
        )

    source_data = json.loads(source_path.read_text(encoding="utf-8"))
    beats = list(source_data.get("beats") or [])
    if not beats:
        raise ValueError(f"No beats found in {source_path}")

    payload = generate_prompts_from_beats(beats, seed=seed)
    if write_missing:
        prompts_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"Generated {len(payload['scenes'])} scene prompts from {source_path.name} -> {prompts_path}", flush=True)
    return payload["scenes"], seed, prompts_path


def derive_project_seed(project_dir: Path) -> int:
    """Return a deterministic fixed seed derived from the project slug."""
    digest = hashlib.sha256(project_dir.name.encode("utf-8")).hexdigest()[:8]
    return max(1, int(digest, 16) % 2_147_483_647)


def _decode_and_save_png(image_bytes: bytes, dest_path: Path, width: int, height: int) -> None:
    """Verify bytes are a non-corrupt 16:9 image, save atomically as PNG, and validate output."""
    with Image.open(BytesIO(image_bytes)) as probe:
        probe.verify()

    tmp_path = dest_path.with_suffix(".tmp.png")
    try:
        with Image.open(BytesIO(image_bytes)) as img:
            src_w, src_h = img.size
            if src_w < 64 or src_h < 64:
                raise ValueError(f"Image dimensions too small: {src_w}x{src_h}")
            aspect = src_w / float(src_h)
            if abs(aspect - TARGET_ASPECT_RATIO) > MAX_ASPECT_DEVIATION:
                raise ValueError(
                    f"Image aspect ratio {aspect:.2f} ({src_w}x{src_h}) is not 16:9"
                )
            rgb = img.convert("RGB")
            if rgb.size != (width, height):
                rgb = rgb.resize((width, height), Image.Resampling.LANCZOS)
            rgb.save(tmp_path, format="PNG")

        # Re-open and verify the written PNG is valid and exact 16:9 target size.
        with Image.open(tmp_path) as check:
            check.verify()
        with Image.open(tmp_path) as check_size:
            if check_size.format != "PNG" or check_size.size != (width, height):
                raise ValueError(
                    f"Saved frame failed PNG validation: format={check_size.format} size={check_size.size}"
                )
        tmp_path.replace(dest_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def download_frame_with_retry(
    url: str,
    dest_path: Path,
    *,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    max_retries: int = DEFAULT_MAX_RETRIES,
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
    base_backoff_sec: float = DEFAULT_BASE_BACKOFF_SEC,
    opener: Any = None,
    sleep_fn: Any = time.sleep,
) -> dict[str, Any]:
    """Download a Pollinations.ai image with exponential backoff and atomic PNG save."""
    fetch = opener or urllib_request.urlopen
    last_err: Exception | None = None

    for attempt in range(1, max_retries + 1):
        req = urllib_request.Request(
            url,
            headers={"User-Agent": "TheCuriosityCatalogue/1.0 (stickman-explainer-pipeline)"},
        )
        try:
            with fetch(req, timeout=timeout_sec) as resp:
                status = int(getattr(resp, "status", 200))
                data = resp.read()
            if status in RETRIABLE_HTTP_CODES:
                raise urllib_error.HTTPError(url, status, f"HTTP {status}", {}, None)
            if not data or len(data) < 256:
                raise ValueError(f"Downloaded payload too small ({len(data)} bytes)")
            _decode_and_save_png(data, dest_path, width=width, height=height)
            return {
                "status": "downloaded",
                "path": str(dest_path),
                "bytes": dest_path.stat().st_size,
                "attempts": attempt,
            }
        except urllib_error.HTTPError as err:
            last_err = err
            if err.code not in RETRIABLE_HTTP_CODES or attempt >= max_retries:
                break
        except (urllib_error.URLError, TimeoutError, OSError, ValueError) as err:
            last_err = err
            if attempt >= max_retries:
                break

        wait = base_backoff_sec * (2 ** (attempt - 1)) + random.uniform(0.0, 0.5)
        print(
            f"Retrying {dest_path.name} in {wait:.1f}s (attempt {attempt}/{max_retries} failed: {last_err})",
            file=sys.stderr,
            flush=True,
        )
        sleep_fn(wait)

    raise RuntimeError(f"Failed to download {dest_path.name} after {max_retries} attempts: {last_err}")


def generate_frames_for_project(
    project_dir: Path,
    *,
    seed: int | None = None,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    model: str = DEFAULT_MODEL,
    max_retries: int = DEFAULT_MAX_RETRIES,
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
    base_backoff_sec: float = DEFAULT_BASE_BACKOFF_SEC,
    delay_sec: float = DEFAULT_REQUEST_DELAY_SEC,
    max_scenes: int | None = None,
    dry_run: bool = False,
    fallback_on_error: bool = True,
    opener: Any = None,
    sleep_fn: Any = time.sleep,
) -> dict[str, Any]:
    """Generate missing 16:9 PNG frames for a project without overwriting existing files.

    Reuses a fixed project seed and falls back per-frame to hand_drawn.py SVG if a
    single frame repeatedly fails to download or validate.
    """
    requested_seed = derive_project_seed(project_dir) if seed is None else seed
    entries, file_seed, prompts_path = load_or_create_scene_prompts(
        project_dir,
        seed=requested_seed,
        write_missing=not dry_run,
    )
    active_seed = seed if seed is not None else file_seed

    if max_scenes is not None and max_scenes >= 0:
        entries = entries[:max_scenes]

    frames_dir = project_dir / "frames"
    if not dry_run:
        frames_dir.mkdir(parents=True, exist_ok=True)

    downloaded = 0
    skipped = 0
    planned = 0
    reused_prev_frame = 0
    fallback_svg = 0
    last_valid_frame: Path | None = None
    results: list[dict[str, Any]] = []

    for idx, entry in enumerate(entries):
        filename = str(entry["filename"])
        dest_path = frames_dir / filename
        if dest_path.exists() and dest_path.stat().st_size > 0:
            skipped += 1
            last_valid_frame = dest_path
            results.append({"filename": filename, "status": "skipped_existing", "path": str(dest_path)})
            continue

        full_prompt = build_visual_prompt(entry["prompt"], bg_mode=entry.get("bg", "light"))
        url = build_pollinations_url(
            full_prompt,
            width=width,
            height=height,
            seed=active_seed,
            model=model,
        )

        if dry_run:
            planned += 1
            results.append(
                {
                    "filename": filename,
                    "status": "dry_run",
                    "bg": entry.get("bg", "light"),
                    "prompt": full_prompt,
                    "url": url,
                }
            )
            continue

        try:
            res = download_frame_with_retry(
                url,
                dest_path,
                width=width,
                height=height,
                max_retries=max_retries,
                timeout_sec=timeout_sec,
                base_backoff_sec=base_backoff_sec,
                opener=opener,
                sleep_fn=sleep_fn,
            )
            downloaded += 1
            last_valid_frame = dest_path
            results.append({"filename": filename, **res})
            print(f"Saved frame {filename} ({res['bytes']} bytes, attempts={res['attempts']})", flush=True)
        except RuntimeError as err:
            if not fallback_on_error:
                raise
            if last_valid_frame is not None and last_valid_frame.exists():
                tmp_copy = dest_path.with_suffix(".tmp.png")
                shutil.copyfile(last_valid_frame, tmp_copy)
                tmp_copy.replace(dest_path)
                reused_prev_frame += 1
                results.append(
                    {
                        "filename": filename,
                        "status": "reused_prev_frame",
                        "source_frame": last_valid_frame.name,
                        "path": str(dest_path),
                        "error": str(err),
                    }
                )
                print(
                    f"Warning: {filename} failed after retries ({err}); reusing previous valid frame "
                    f"{last_valid_frame.name} (Ken Burns rotation keeps visual continuity).",
                    file=sys.stderr,
                    flush=True,
                )
            else:
                fallback_svg += 1
                results.append({"filename": filename, "status": "fallback_svg", "error": str(err)})
                print(
                    f"Warning: {filename} failed after retries ({err}) with no prior valid frame; "
                    f"falling back to hand_drawn.py SVG.",
                    file=sys.stderr,
                    flush=True,
                )

        if delay_sec > 0 and idx < len(entries) - 1:
            sleep_fn(delay_sec)

    summary = {
        "project_dir": str(project_dir),
        "prompts_file": str(prompts_path),
        "frames_dir": str(frames_dir),
        "seed": active_seed,
        "width": width,
        "height": height,
        "model": model,
        "total": len(entries),
        "downloaded": downloaded,
        "skipped": skipped,
        "planned": planned,
        "reused_prev_frame": reused_prev_frame,
        "fallback_svg": fallback_svg,
        "results": results,
    }
    print(
        f"Frames summary: total={len(entries)} downloaded={downloaded} skipped={skipped} "
        f"reused_prev_frame={reused_prev_frame} fallback_svg={fallback_svg} planned={planned} seed={active_seed}",
        flush=True,
    )
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate 16:9 stickman illustrations from Pollinations.ai (skips existing frames)."
    )
    parser.add_argument("--slug", required=True, help="Project slug inside projects/<slug>/")
    parser.add_argument("--project-dir", type=Path, help="Override project directory path")
    parser.add_argument("--seed", type=int, default=None, help="Fixed generation seed (default: file seed or deterministic project seed)")
    parser.add_argument("--width", type=int, default=DEFAULT_WIDTH, help="Frame width in pixels (default: 1280)")
    parser.add_argument("--height", type=int, default=DEFAULT_HEIGHT, help="Frame height in pixels (default: 720)")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Pollinations model name (default: {DEFAULT_MODEL})")
    parser.add_argument("--max-retries", type=int, default=DEFAULT_MAX_RETRIES)
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_SEC)
    parser.add_argument("--base-backoff", type=float, default=DEFAULT_BASE_BACKOFF_SEC)
    parser.add_argument("--delay", type=float, default=DEFAULT_REQUEST_DELAY_SEC, help="Pause between requests in seconds")
    parser.add_argument("--max-scenes", type=int, default=None, help="Optional cap on number of scenes to process")
    parser.add_argument("--dry-run", action="store_true", help="Build prompts & URLs without downloading")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    project_dir = args.project_dir or (BASE_DIR / "projects" / args.slug)
    if not project_dir.exists():
        raise FileNotFoundError(f"Project directory not found: {project_dir}")

    summary = generate_frames_for_project(
        project_dir,
        seed=args.seed,
        width=args.width,
        height=args.height,
        model=args.model,
        max_retries=args.max_retries,
        timeout_sec=args.timeout,
        base_backoff_sec=args.base_backoff,
        delay_sec=args.delay,
        max_scenes=args.max_scenes,
        dry_run=args.dry_run,
    )
    if args.dry_run:
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
