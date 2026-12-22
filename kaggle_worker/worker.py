#!/usr/bin/env python3
"""Kaggle T4 x2 hybrid render worker for The Curiosity Catalogue.

Reads `scenes.json` (or `scenes_prompts.json`), synthesizes narration SOLELY with
Orpheus TTS (`canopylabs/orpheus-3b-0.1-ft`, voice `tara`, `repetition_penalty=1.1`,
with quantized 4-bit fallback), generates ALL static frames with SDXL-Turbo /
SDXL-Lightning on GPU, generates AI video clips ONLY for scenes where `"animate": true`
(respecting `max_animated = min(15, max(1, int(est_minutes)))`), and assembles the
crisp 1080p MP4 render (Lanczos + unsharp + CRF 18).

Run with `--dry-run` locally to validate a `scenes.json` plan without GPU weights.
"""

from __future__ import annotations

import argparse
import asyncio
from contextlib import contextmanager
import gc
import importlib.util
import inspect
import json
import multiprocessing
import os
from pathlib import Path
import queue
import re
import subprocess
import sys
import threading
import time
import types
from typing import Any
import urllib.request

DEFAULT_IMAGE_MODEL = os.environ.get("SDXL_MODEL_ID", "stabilityai/sdxl-turbo")
DEFAULT_VIDEO_MODEL = os.environ.get("VIDEO_MODEL_ID", "stabilityai/stable-video-diffusion-img2vid-xt-1-1")
DEFAULT_SVD_WIDTH = 1024
DEFAULT_SVD_HEIGHT = 576
DEFAULT_SVD_FPS = 7
DEFAULT_SVD_NUM_FRAMES = 25
DEFAULT_SVD_DECODE_CHUNK_SIZE = 2
DEFAULT_ORPHEUS_MODEL = os.environ.get("ORPHEUS_MODEL_ID", "canopylabs/orpheus-3b-0.1-ft")
DEFAULT_ORPHEUS_QUANT_MODEL = os.environ.get("ORPHEUS_QUANT_MODEL_ID", "unsloth/orpheus-3b-0.1-ft-unsloth-bnb-4bit")
DEFAULT_ORPHEUS_VOICE = "tara"
DEFAULT_ORPHEUS_REPETITION_PENALTY = 1.1
DEFAULT_FPS = 30
MAX_ANIMATED_HARD_CAP = 15

ORPHEUS_EMOTION_TAG_PATTERN = re.compile(
    r"<\s*(?:chuckle|sigh|gasp|laugh|groan)\s*>",
    flags=re.IGNORECASE,
)

_PROGRESS_TOPIC: str = ""
_PROGRESS_DRY_RUN: bool = False
_HF_TOKEN: str = ""


def set_progress_context(*, topic: str | None = None, dry_run: bool = False) -> None:
    """Configure default ntfy progress topic and dry-run suppression for this process."""
    global _PROGRESS_TOPIC, _PROGRESS_DRY_RUN
    _PROGRESS_TOPIC = str(topic or "").strip()
    _PROGRESS_DRY_RUN = bool(dry_run)


def resolve_hf_token(meta: dict[str, Any] | None = None) -> str:
    """Resolve HF_TOKEN from env, private scenes.json metadata, or Kaggle Secrets (never logged)."""
    for env_name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        val = str(os.environ.get(env_name) or "").strip()
        if val:
            return val
    if meta:
        val = str(meta.get("hf_token") or "").strip()
        if val:
            return val
    if _HF_TOKEN:
        return _HF_TOKEN
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore[import-not-found]

        val = str(UserSecretsClient().get_secret("HF_TOKEN") or "").strip()
        if val:
            return val
    except Exception:
        pass
    return ""


def configure_hf_auth(
    token: str | None = None,
    *,
    meta: dict[str, Any] | None = None,
    dry_run: bool = False,
) -> bool:
    """Authenticate huggingface_hub and export HF_TOKEN/HUGGING_FACE_HUB_TOKEN for vLLM/Orpheus."""
    global _HF_TOKEN
    resolved = str(token or "").strip() or resolve_hf_token(meta)
    if not resolved:
        return False
    _HF_TOKEN = resolved
    os.environ["HF_TOKEN"] = resolved
    os.environ["HUGGING_FACE_HUB_TOKEN"] = resolved
    if dry_run:
        return True
    try:
        from huggingface_hub import login  # type: ignore[import-not-found]

        login(token=resolved, add_to_git_credential=False)
    except Exception as exc:
        print(f"Warning: huggingface_hub.login() failed ({type(exc).__name__}); relying on HF_TOKEN env var.")
    print("Hugging Face authentication configured via HF_TOKEN.")
    return True


def report_progress(msg: str, *, topic: str | None = None, dry_run: bool | None = None) -> bool:
    """Send a best-effort, non-blocking live progress update to ntfy.sh (3s timeout, silent errors)."""
    is_dry = _PROGRESS_DRY_RUN if dry_run is None else bool(dry_run)
    resolved_topic = str(topic if topic is not None else (os.environ.get("PROGRESS_TOPIC") or _PROGRESS_TOPIC)).strip()
    if is_dry or not resolved_topic:
        return False
    try:
        req = urllib.request.Request(
            f"https://ntfy.sh/{resolved_topic}",
            data=str(msg).strip().encode("utf-8"),
            method="POST",
            headers={"Title": "Curiosity Kaggle Worker"},
        )
        with urllib.request.urlopen(req, timeout=3):
            return True
    except Exception:
        return False


def strip_emotion_tags(text: str) -> str:
    """Remove inline Orpheus emotion tags (<chuckle>, <sigh>, <gasp>, <laugh>, <groan>) cleanly."""
    cleaned = ORPHEUS_EMOTION_TAG_PATTERN.sub(" ", str(text or ""))
    cleaned = re.sub(r"\s+", " ", cleaned)
    return re.sub(r"\s+([,.!?;:])", r"\1", cleaned).strip()

FFMPEG_CRISP_VF = (
    "scale=1920:1080:force_original_aspect_ratio=increase:flags=lanczos,"
    "crop=1920:1080,"
    "unsharp=5:5:0.7:3:3:0.0"
)


def compute_max_animated(estimated_duration_minutes: float) -> int:
    return min(MAX_ANIMATED_HARD_CAP, max(1, int(estimated_duration_minutes)))


ORPHEUS_WHEELS_DIR = Path("/kaggle/input/orpheus-wheels")
ORPHEUS_PIP_PACKAGES = ("orpheus-speech", "bitsandbytes>=0.48.1", "snac")
ORPHEUS_RUNTIME_DEPS: tuple[tuple[str, str], ...] = (
    ("vllm", "vllm"),
    ("snac", "snac"),
    ("einops", "einops"),
    ("huggingface_hub", "huggingface-hub"),
    ("packaging", "packaging"),
)
TRACKED_VERSION_PACKAGES: tuple[str, ...] = (
    "torch",
    "vllm",
    "transformers",
    "huggingface_hub",
    "diffusers",
    "snac",
    "bitsandbytes",
    "einops",
    "packaging",
)


def _format_installed_versions() -> str:
    """Return a concise single-line summary of installed package versions."""
    import importlib.metadata

    parts: list[str] = []
    for pkg in TRACKED_VERSION_PACKAGES:
        try:
            ver = importlib.metadata.version(pkg)
        except Exception:
            try:
                ver = importlib.metadata.version(pkg.replace("_", "-"))
            except Exception:
                ver = "missing"
        parts.append(f"{pkg}={ver}")
    return ", ".join(parts)


def _ensure_huggingface_hub_compatible(*, dry_run: bool = False) -> None:
    """Upgrade huggingface_hub if it lacks EgressLimitError expected by newer vLLM."""
    need_upgrade = False
    try:
        import huggingface_hub.errors as hf_errors  # type: ignore[import-not-found]

        if not hasattr(hf_errors, "EgressLimitError"):
            need_upgrade = True
    except Exception:
        need_upgrade = True
    if need_upgrade:
        print("Upgrading huggingface_hub (missing EgressLimitError required by vllm)...")
        report_progress("Startup: upgrading huggingface_hub for vllm compatibility", dry_run=dry_run)
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "-U", "huggingface_hub"],
            check=True,
        )
        # Clear cached huggingface_hub submodules so the upgraded package is imported fresh.
        for mod_name in [m for m in list(sys.modules) if m == "huggingface_hub" or m.startswith("huggingface_hub.")]:
            sys.modules.pop(mod_name, None)
        print("Upgraded huggingface_hub.")


def _smoke_import_runtime_stack(*, dry_run: bool = False) -> None:
    """Verify key runtime packages and symbols import cleanly; fail fast with exact versions."""
    versions = _format_installed_versions()
    print(f"Installed versions: {versions}")
    try:
        from huggingface_hub.errors import EgressLimitError  # noqa: F401
        from transformers import AutoTokenizer  # noqa: F401
        from vllm import AsyncEngineArgs, AsyncLLMEngine, SamplingParams  # noqa: F401
        from snac import SNAC  # noqa: F401
        import bitsandbytes  # noqa: F401
        from diffusers import AutoPipelineForText2Image, StableVideoDiffusionPipeline  # noqa: F401
        from orpheus_tts import OrpheusModel  # noqa: F401
    except Exception as exc:
        msg = f"Import check FAILED: {type(exc).__name__}: {exc} | {versions}"
        print(msg, file=sys.stderr, flush=True)
        report_progress(msg[:350], dry_run=dry_run)
        raise
    print("Smoke-import check PASSED (vllm, orpheus_tts, snac, bitsandbytes, diffusers, transformers, huggingface_hub.EgressLimitError).")
    report_progress(f"Startup: smoke imports OK | {versions}"[:350], dry_run=dry_run)


def _ensure_runtime_deps_present(*, dry_run: bool = False) -> None:
    """Install any missing runtime deps (especially vllm) skipped by --no-deps."""
    missing = [pip_name for mod_name, pip_name in ORPHEUS_RUNTIME_DEPS if importlib.util.find_spec(mod_name) is None]
    if not missing:
        print("Confirmed all Orpheus runtime deps present (vllm, snac, einops, huggingface_hub, packaging).")
    else:
        print(f"Missing runtime dep(s) after --no-deps install: {', '.join(missing)}; installing via online pip...")
        report_progress(f"Startup: installing missing runtime dep(s): {', '.join(missing)}", dry_run=dry_run)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=True)
        print(f"Installed missing runtime dep(s): {', '.join(missing)}")
    _ensure_huggingface_hub_compatible(dry_run=dry_run)


def ensure_orpheus_installed(*, dry_run: bool = False) -> None:
    """Verify `orpheus_tts` and required runtime deps (incl. `vllm` & `huggingface_hub`) are importable."""
    if dry_run:
        return
    need_orpheus = importlib.util.find_spec("orpheus_tts") is None
    if need_orpheus:
        print("Installing orpheus-speech for Orpheus TTS...")
        installed_offline = False
        if ORPHEUS_WHEELS_DIR.is_dir():
            print(f"Installing {' '.join(ORPHEUS_PIP_PACKAGES)} offline (--no-deps) from {ORPHEUS_WHEELS_DIR}...")
            report_progress("Startup: installing orpheus-speech from offline wheels", dry_run=dry_run)
            try:
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "pip",
                        "install",
                        "-q",
                        "--no-index",
                        "--no-deps",
                        "--find-links",
                        str(ORPHEUS_WHEELS_DIR),
                        *ORPHEUS_PIP_PACKAGES,
                    ],
                    check=True,
                )
                installed_offline = True
                print(f"Offline wheel install SUCCEEDED (--no-deps) from {ORPHEUS_WHEELS_DIR}.")
                report_progress("Startup: offline wheels installed OK", dry_run=dry_run)
            except subprocess.CalledProcessError as exc:
                print(
                    f"Warning: offline wheel install from {ORPHEUS_WHEELS_DIR} FAILED ({exc}); "
                    "falling back to online pip."
                )
                report_progress("Startup: offline wheels failed; falling back to online pip", dry_run=dry_run)
        else:
            print(f"Offline wheel dir {ORPHEUS_WHEELS_DIR} not found; using online pip.")
        if not installed_offline:
            has_vllm = importlib.util.find_spec("vllm") is not None
            pip_cmd = [sys.executable, "-m", "pip", "install", "-q"]
            if has_vllm:
                pip_cmd.append("--no-deps")
                print(f"Installing {' '.join(ORPHEUS_PIP_PACKAGES)} online via pip (--no-deps; vllm already present)...")
            else:
                print(f"Installing {' '.join(ORPHEUS_PIP_PACKAGES)} online via pip...")
            pip_cmd.extend(ORPHEUS_PIP_PACKAGES)
            report_progress("Startup: installing orpheus-speech (online pip)", dry_run=dry_run)
            subprocess.run(pip_cmd, check=True)
            print("Online pip install completed.")
    _ensure_runtime_deps_present(dry_run=dry_run)
    _smoke_import_runtime_stack(dry_run=dry_run)


def load_scenes_plan(input_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    for name in ("scenes.json", "scenes_prompts.json"):
        candidate = input_dir / name
        if candidate.exists():
            raw = json.loads(candidate.read_text(encoding="utf-8"))
            scenes = list(raw.get("scenes", raw) if isinstance(raw, dict) else raw)
            script_path = input_dir / "script.json"
            beat_text_by_id: dict[int, str] = {}
            sent_text_by_id: dict[int, str] = {}
            if script_path.exists():
                script_raw = json.loads(script_path.read_text(encoding="utf-8"))
                for s in script_raw.get("sentences") or []:
                    if s.get("sentence_id") is not None:
                        sent_text_by_id[int(s["sentence_id"])] = str(s.get("text") or "").strip()
                for b in script_raw.get("beats") or []:
                    bid = b.get("beat_id")
                    if bid is not None:
                        txt = str(b.get("text") or "").strip()
                        if not txt and b.get("sentence_id") is not None:
                            txt = sent_text_by_id.get(int(b["sentence_id"]), "")
                        beat_text_by_id[int(bid)] = txt
            for sc in scenes:
                sc["animate"] = bool(sc.get("animate", False))
                if not str(sc.get("narration_text") or sc.get("text") or "").strip():
                    bid = sc.get("beat_id") or sc.get("scene_id")
                    if bid is not None and beat_text_by_id.get(int(bid)):
                        sc["narration_text"] = beat_text_by_id[int(bid)]
            meta = raw if isinstance(raw, dict) else {"scenes": scenes}
            return meta, scenes
    raise FileNotFoundError(f"Neither scenes.json nor scenes_prompts.json found in {input_dir}")


DEFAULT_SDXL_STEPS = 6
DEFAULT_SDXL_GUIDANCE_SCALE = 1.5
DEFAULT_NEGATIVE_PROMPT = (
    "comic, comic book, comic strip, multi-panel, panel, grid, split screen, collage, "
    "storyboard, page, border, frame, speech bubble, thought bubble, dialogue, caption, "
    "text, words, letters, numbers, watermark, logo, messy sketch, rough doodle, "
    "MS Paint, crude, cluttered background, realistic, 3d render, photo, shading, gradient, dark void"
)

_COMIC_TRIGGER_RE = re.compile(
    r"\b(?:multi[- ]?panel|split[- ]?panel|comic(?:\s+book|\s+strip)?|storyboard|panel|strip|page|"
    r"dialogue|speech\s+bubbles?|thought\s+bubbles?|captions?|labels?|text|words|letters|numbers)\b",
    flags=re.IGNORECASE,
)
_BOILERPLATE_CLAUSE_RE = re.compile(
    r"(?:simple\s+flat-colored\s+setting(?:\s+with\s+open\s+breathing\s+room)?|"
    r"thick\s+(?:clean\s+|crisp\s+)?black\s+ink\s+outlines|"
    r"flat\s+solid\s+(?:warm\s+)?colors|"
    r"(?:zero|no)\s+(?:text|words|letters|numbers|labels|captions|gradients|shadows|clutter|3d|shading|watermark)|"
    r"#[0-9A-Fa-f]{6})",
    flags=re.IGNORECASE,
)


def build_sdxl_scene_prompt(scene: dict[str, Any], *, style_lock: str = "") -> str:
    """Build a polished Ink Explainer 2D illustration prompt free of comic/grid triggers."""
    del style_lock  # Ignore legacy style_lock strings that contain comic/panel triggers.
    raw = str(scene.get("prompt") or scene.get("narration_text") or scene.get("text") or "").strip()
    cleaned = strip_emotion_tags(raw)
    cleaned = _BOILERPLATE_CLAUSE_RE.sub("", cleaned)
    cleaned = _COMIC_TRIGGER_RE.sub("", cleaned)
    cleaned = re.sub(r"\s*,\s*,+", ", ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,.;:")
    if len(cleaned) > 220:
        cleaned = cleaned[:220].rsplit(" ", 1)[0].rstrip(" ,.;:")
    if not cleaned:
        cleaned = "a round white-head stickman standing thoughtfully in a warm pastel room"
    return (
        "clean 2D hand-drawn explainer illustration, "
        "thick crisp black ink outlines, "
        "flat solid warm colors, "
        "expressive round white-head stickman character with thin black limbs, "
        "simple uncluttered full-frame scene with colored background, "
        f"{cleaned}, "
        "no text, no shadows, no gradients"
    )


def generate_static_frames(
    scenes: list[dict[str, Any]],
    style_lock: str,
    frames_dir: Path,
    *,
    model_id: str = DEFAULT_IMAGE_MODEL,
    width: int = 1024,
    height: int = 576,
    steps: int = DEFAULT_SDXL_STEPS,
    guidance_scale: float = DEFAULT_SDXL_GUIDANCE_SCALE,
    negative_prompt: str = DEFAULT_NEGATIVE_PROMPT,
    dry_run: bool = False,
) -> list[Path]:
    """Generate static 16:9 PNG frames for ALL scenes on Kaggle T4 GPU using SDXL-Turbo / SDXL-Lightning."""
    frames_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []

    if dry_run:
        for idx, sc in enumerate(scenes, start=1):
            filename = str(sc.get("filename") or f"scene_{idx:02d}.png")
            outputs.append(frames_dir / filename)
        print(f"[DRY RUN] Would generate {len(outputs)} static frames using {model_id} ({width}x{height}, steps={steps}).")
        return outputs

    import torch
    from diffusers import AutoPipelineForText2Image

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    pipe = AutoPipelineForText2Image.from_pretrained(model_id, torch_dtype=dtype, variant="fp16" if device == "cuda" else None)
    pipe = pipe.to(device)
    if device == "cuda":
        pipe.enable_attention_slicing()

    seed = int(os.environ.get("RENDER_SEED", "42"))
    total_frames = len(scenes)
    report_progress(f"Frames: starting SDXL generation (0/{total_frames})", dry_run=dry_run)
    try:
        for idx, sc in enumerate(scenes, start=1):
            filename = str(sc.get("filename") or f"scene_{idx:02d}.png")
            dest = frames_dir / filename
            if dest.exists() and dest.stat().st_size > 0:
                outputs.append(dest)
                continue
            prompt = build_sdxl_scene_prompt(sc, style_lock=style_lock)
            gen = torch.Generator(device=device).manual_seed(seed + idx)
            pipe_kwargs: dict[str, Any] = {
                "prompt": prompt,
                "width": width,
                "height": height,
                "num_inference_steps": steps,
                "guidance_scale": guidance_scale,
                "generator": gen,
            }
            if guidance_scale > 1.0 and negative_prompt:
                pipe_kwargs["negative_prompt"] = negative_prompt
            image = pipe(**pipe_kwargs).images[0]
            image.save(dest, format="PNG")
            outputs.append(dest)
            print(f"Generated static frame {dest.name} ({width}x{height})")
            if idx % 20 == 0 or idx == total_frames:
                report_progress(f"Frames: generated {idx}/{total_frames}", dry_run=dry_run)
    finally:
        del pipe
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

    return outputs


def _export_svd_clip_1080p(
    raw_mp4: Path,
    out_mp4: Path,
    *,
    duration_sec: float,
    fps: int = DEFAULT_FPS,
) -> None:
    """Loop/trim raw SVD clip to match scene duration at crisp 1920x1080 Lanczos + unsharp + CRF 18."""
    tmp_out = out_mp4.with_suffix(".tmp.mp4")
    cmd = [
        "ffmpeg", "-y",
        "-stream_loop", "-1",
        "-i", str(raw_mp4),
        "-vf", f"{FFMPEG_CRISP_VF},fps={fps}",
        "-t", f"{duration_sec:.3f}",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
        "-an", "-movflags", "+faststart",
        str(tmp_out),
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    tmp_out.replace(out_mp4)


def generate_animated_clips(
    scenes: list[dict[str, Any]],
    frames_dir: Path,
    clips_dir: Path,
    *,
    video_model_id: str = DEFAULT_VIDEO_MODEL,
    fps: int = DEFAULT_FPS,
    svd_pipe: Any = None,
    dry_run: bool = False,
) -> dict[int, Path]:
    """Generate SVD-XT 1080p H.264 clips ONLY for scenes marked `"animate": true`.

    Returns a mapping `{scene_id: clip_path}` for clips that succeeded. Any scene
    that fails or OOMs logs a warning and is omitted so assembly falls back cleanly
    to the static frame with Ken Burns zoompan.
    """
    animated = [sc for sc in scenes if sc.get("animate")]
    clips_dir.mkdir(parents=True, exist_ok=True)
    produced: dict[int, Path] = {}

    if dry_run:
        for sc in animated:
            sid = int(sc.get("scene_id") or sc.get("beat_id") or 0)
            produced[sid] = clips_dir / f"clip_{sid:02d}.mp4"
        print(
            f"[DRY RUN] Would generate {len(produced)} AI video clip(s) using {video_model_id} "
            f"(fp16 + enable_model_cpu_offload, skipping {len(scenes) - len(produced)} static scenes)."
        )
        return produced

    if not animated:
        print("No scenes marked animate=true; skipping AI video generation.")
        return produced

    pipe = svd_pipe
    torch_mod: Any = None
    try:
        import torch
        from diffusers import StableVideoDiffusionPipeline
        from diffusers.utils import export_to_video
        from PIL import Image

        torch_mod = torch
        if pipe is None:
            pipe = StableVideoDiffusionPipeline.from_pretrained(
                video_model_id,
                torch_dtype=torch.float16,
                variant="fp16",
            )
            pipe.enable_model_cpu_offload()
            if hasattr(pipe, "enable_attention_slicing"):
                pipe.enable_attention_slicing()
            print(
                f"Loaded SVD-XT pipeline: {video_model_id} "
                f"(fp16, enable_model_cpu_offload, decode_chunk_size={DEFAULT_SVD_DECODE_CHUNK_SIZE})"
            )
    except Exception as load_exc:
        print(
            f"Warning: could not initialize SVD-XT pipeline '{video_model_id}' ({load_exc}); "
            "falling back to static Ken Burns zoompan for all animated scenes.",
            file=sys.stderr,
        )
        return produced

    seed = int(os.environ.get("RENDER_SEED", "42"))
    total_anim = len(animated)
    for anim_idx, sc in enumerate(animated, start=1):
        sid = int(sc.get("scene_id") or sc.get("beat_id") or 0)
        frame_path = frames_dir / str(sc.get("filename") or f"scene_{sid:02d}.png")
        clip_path = clips_dir / f"clip_{sid:02d}.mp4"
        raw_path = clips_dir / f"raw_svd_{sid:02d}.mp4"
        duration_sec = max(0.5, float(sc.get("duration_sec") or 3.0))

        if clip_path.exists() and clip_path.stat().st_size > 0:
            produced[sid] = clip_path
            continue

        report_progress(f"SVD-XT: starting clip {anim_idx}/{total_anim} (scene {sid})", dry_run=dry_run)
        try:
            with Image.open(frame_path) as img:
                init_image = img.convert("RGB").resize((DEFAULT_SVD_WIDTH, DEFAULT_SVD_HEIGHT), Image.Resampling.LANCZOS)
            gen = torch_mod.manual_seed(seed + sid)
            frames = pipe(
                init_image,
                num_frames=DEFAULT_SVD_NUM_FRAMES,
                decode_chunk_size=DEFAULT_SVD_DECODE_CHUNK_SIZE,
                motion_bucket_id=127,
                fps=DEFAULT_SVD_FPS,
                generator=gen,
            ).frames[0]
            export_to_video(frames, str(raw_path), fps=DEFAULT_SVD_FPS)
            _export_svd_clip_1080p(raw_path, clip_path, duration_sec=duration_sec, fps=fps)
            produced[sid] = clip_path
            print(f"Generated SVD-XT 1080p clip {clip_path.name} ({duration_sec:.2f}s)")
            report_progress(f"SVD-XT: completed clip {anim_idx}/{total_anim} (scene {sid})", dry_run=dry_run)
        except Exception as exc:
            if clip_path.exists():
                clip_path.unlink()
            print(
                f"Warning: SVD-XT failed on scene {sid} ({exc}); "
                "falling back to static frame with Ken Burns zoompan.",
                file=sys.stderr,
            )
            report_progress(f"SVD-XT fallback on scene {sid}: {type(exc).__name__}", dry_run=dry_run)
            if torch_mod is not None and torch_mod.cuda.is_available():
                torch_mod.cuda.empty_cache()
        finally:
            if raw_path.exists():
                raw_path.unlink()

    return produced


def build_scene_ffmpeg_cmd(
    *,
    scene: dict[str, Any],
    frame_path: Path,
    clip_path: Path | None,
    duration_sec: float,
    out_seg: Path,
    fps: int = DEFAULT_FPS,
) -> list[str]:
    """Build crisp 1080p Lanczos + unsharp + CRF 18 FFmpeg command for a static or animated scene."""
    if scene.get("animate") and clip_path is not None and clip_path.exists():
        return [
            "ffmpeg", "-y", "-stream_loop", "-1", "-i", str(clip_path),
            "-vf", f"{FFMPEG_CRISP_VF},fps={fps}",
            "-t", f"{duration_sec:.3f}",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
            str(out_seg),
        ]

    # Static scene: subtle smooth Ken Burns zoom-in with crisp 1920x1080 Lanczos + unsharp
    n_frames = max(1, int(round(duration_sec * fps)))
    vf = (
        f"scale=1920:1080:force_original_aspect_ratio=increase:flags=lanczos,"
        f"crop=1920:1080,"
        f"zoompan=z='min(zoom+0.0008,1.08)':d={n_frames}:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s=1920x1080:fps={fps},"
        f"unsharp=5:5:0.7:3:3:0.0"
    )
    return [
        "ffmpeg", "-y", "-loop", "1", "-i", str(frame_path),
        "-vf", vf,
        "-t", f"{duration_sec:.3f}",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
        str(out_seg),
    ]


def collect_narration_beats(scenes: list[dict[str, Any]]) -> list[str]:
    """Extract ordered unique narration lines preserving inline Orpheus emotion tags."""
    lines: list[str] = []
    seen_clean: set[str] = set()
    for sc in scenes:
        raw = str(sc.get("narration_text") or sc.get("text") or "").strip()
        if not raw:
            continue
        key = strip_emotion_tags(raw)
        if key and key in seen_clean:
            continue
        if key:
            seen_clean.add(key)
        lines.append(raw)
    return lines


def release_orpheus_vllm(engine: Any) -> None:
    """Shut down vLLM EngineCore subprocesses and reclaim GPU VRAM before SDXL/SVD-XT."""
    try:
        async_llm = getattr(engine, "engine", None)
        if async_llm is not None:
            shutdown_fn = getattr(async_llm, "shutdown", None)
            if callable(shutdown_fn):
                shutdown_fn()
            engine_core = getattr(async_llm, "engine_core", None)
            core_shutdown = getattr(engine_core, "shutdown", None) if engine_core is not None else None
            if callable(core_shutdown):
                core_shutdown()
    except Exception as exc:
        print(f"Warning: vLLM shutdown hook raised {type(exc).__name__}: {exc}")

    try:
        del engine
    except Exception:
        pass

    surviving: list[int] = []
    for child in multiprocessing.active_children():
        try:
            if child.is_alive():
                print(f"Terminating lingering child process: {child.name} (pid={child.pid})")
                child.terminate()
                child.join(timeout=3)
                if child.is_alive():
                    child.kill()
                    child.join(timeout=2)
                if child.is_alive():
                    surviving.append(child.pid)
        except Exception as exc:
            print(f"Warning: failed to terminate child process {getattr(child, 'pid', '?')}: {exc}")
    if surviving:
        print(f"Warning: child process(es) still alive after kill: {surviving}")
    else:
        print("Confirmed all vLLM/EngineCore child processes exited.")

    try:
        import orpheus_tts.decoder as orpheus_decoder  # type: ignore[import-not-found]

        snac_model = getattr(orpheus_decoder, "model", None)
        if snac_model is not None and hasattr(snac_model, "to"):
            snac_model.to("cpu")
            orpheus_decoder.model = None
            del snac_model
            print("Moved Orpheus SNAC decoder off CUDA.")
    except Exception:
        pass

    gc.collect()
    vram_msg = "CUDA unavailable"
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
            free_b, total_b = torch.cuda.mem_get_info()
            vram_msg = f"CUDA VRAM free: {free_b / (1024**3):.2f}/{total_b / (1024**3):.2f} GiB"
    except Exception as exc:
        vram_msg = f"VRAM check failed ({type(exc).__name__})"
    print(f"Released Orpheus/vLLM engine and cleared CUDA cache | {vram_msg}")
    report_progress(f"VRAM after Orpheus teardown: {vram_msg}")


@contextmanager
def _persistent_orpheus_asyncio_loop(*, per_line_timeout: float = 180.0):
    """Run all orpheus_tts asyncio.run() calls on one persistent event loop so vLLM v1 stays alive."""
    loop = asyncio.new_event_loop()
    ready = threading.Event()
    errors: list[BaseException] = []

    def _loop_runner() -> None:
        asyncio.set_event_loop(loop)
        ready.set()
        loop.run_forever()

    thread = threading.Thread(target=_loop_runner, name="orpheus-vllm-loop", daemon=True)
    thread.start()
    ready.wait(timeout=5.0)

    patched_modules: list[tuple[Any, Any]] = []
    target_mod: Any = None
    try:
        import orpheus_tts.engine_class as orpheus_engine_cls  # type: ignore[import-not-found]

        if hasattr(orpheus_engine_cls, "asyncio"):
            target_mod = orpheus_engine_cls
    except Exception:
        pass

    def _run_on_persistent_loop(coro: Any, *args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        fut = asyncio.run_coroutine_threadsafe(coro, loop)
        try:
            return fut.result(timeout=per_line_timeout)
        except BaseException as exc:
            errors.append(exc)
            print(f"ERROR in Orpheus async_producer: {type(exc).__name__}: {exc}", flush=True)
            report_progress(f"Orpheus async ERROR: {type(exc).__name__}: {str(exc)[:140]}")
            raise

    # Replace ONLY engine_class's module-level `asyncio` binding with a lightweight proxy
    # so decoder.py's tokens_decoder_sync keeps the real asyncio.run (avoiding self-deadlock!).
    if target_mod is not None:
        orig_asyncio_mod = target_mod.asyncio
        target_mod.asyncio = types.SimpleNamespace(run=_run_on_persistent_loop)
        patched_modules.append((target_mod, orig_asyncio_mod))

    try:
        yield errors
    finally:
        for mod, orig_asyncio_mod in patched_modules:
            mod.asyncio = orig_asyncio_mod
        try:
            if loop.is_running():
                loop.call_soon_threadsafe(loop.stop)
            thread.join(timeout=5.0)
        finally:
            try:
                loop.close()
            except Exception:
                pass


def _collect_line_audio_chunks(
    syn_tokens: Any,
    *,
    errors: list[BaseException],
    timeout_sec: float = 180.0,
) -> list[bytes]:
    """Drain an Orpheus token generator without silent hangs on background thread failures."""
    sentinel = object()
    out_q: queue.Queue[Any] = queue.Queue()

    def _drain() -> None:
        try:
            for chunk in syn_tokens:
                out_q.put(chunk)
        except BaseException as exc:
            out_q.put(exc)
        finally:
            out_q.put(sentinel)

    worker = threading.Thread(target=_drain, name="orpheus-line-drain", daemon=True)
    worker.start()

    chunks: list[bytes] = []
    deadline = time.monotonic() + timeout_sec
    while True:
        if errors:
            raise RuntimeError(f"Orpheus background task failed: {errors[-1]}") from errors[-1]
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"Orpheus TTS line synthesis timed out after {timeout_sec:.0f}s.")
        try:
            item = out_q.get(timeout=min(1.0, remaining))
        except queue.Empty:
            continue
        if item is sentinel:
            break
        if isinstance(item, BaseException):
            raise item
        chunks.append(item)
    return chunks


@contextmanager
def _patch_vllm_engine_args(
    *,
    dtype: str = "half",
    max_model_len: int = 4096,
    gpu_memory_utilization: float = 0.75,
):
    """Temporarily forward dtype, max_model_len, and gpu_memory_utilization into vLLM AsyncEngineArgs."""
    patched_targets: list[tuple[Any, Any]] = []
    seen_cls: set[int] = set()
    candidates: list[Any] = []
    try:
        import vllm.engine.arg_utils as vllm_arg_utils  # type: ignore[import-not-found]

        if hasattr(vllm_arg_utils, "AsyncEngineArgs"):
            candidates.append(vllm_arg_utils.AsyncEngineArgs)
    except Exception:
        pass
    try:
        import orpheus_tts.engine_class as orpheus_engine_cls  # type: ignore[import-not-found]

        if hasattr(orpheus_engine_cls, "AsyncEngineArgs"):
            candidates.append(orpheus_engine_cls.AsyncEngineArgs)
    except Exception:
        pass

    for cls in candidates:
        if id(cls) in seen_cls:
            continue
        seen_cls.add(id(cls))
        orig_init = cls.__init__

        def _make_wrapped(orig: Any) -> Any:
            def _wrapped_init(self: Any, *args: Any, **kwargs: Any) -> Any:
                kwargs["dtype"] = dtype
                kwargs["max_model_len"] = max_model_len
                kwargs["gpu_memory_utilization"] = gpu_memory_utilization
                return orig(self, *args, **kwargs)

            return _wrapped_init

        cls.__init__ = _make_wrapped(orig_init)
        patched_targets.append((cls, orig_init))

    try:
        yield
    finally:
        for cls, orig_init in patched_targets:
            cls.__init__ = orig_init


def _instantiate_orpheus_model(
    orpheus_cls: Any,
    *,
    model_name: str,
    dtype: str = "half",
    max_model_len: int = 4096,
    gpu_memory_utilization: float = 0.75,
) -> Any:
    """Instantiate OrpheusModel across versions while enforcing T4-safe vLLM engine args."""
    init_kwargs: dict[str, Any] = {"model_name": model_name}
    try:
        sig = inspect.signature(orpheus_cls.__init__)
        params = sig.parameters
        accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        if "dtype" in params or accepts_var_kw:
            init_kwargs["dtype"] = dtype
    except Exception:
        pass

    with _patch_vllm_engine_args(
        dtype=dtype,
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_memory_utilization,
    ):
        return orpheus_cls(**init_kwargs)


def synthesize_audio_orpheus(
    scenes: list[dict[str, Any]],
    out_wav: Path,
    *,
    model_id: str = DEFAULT_ORPHEUS_MODEL,
    quant_model_id: str = DEFAULT_ORPHEUS_QUANT_MODEL,
    voice: str = DEFAULT_ORPHEUS_VOICE,
    repetition_penalty: float = DEFAULT_ORPHEUS_REPETITION_PENALTY,
    dtype: str = "half",
    max_model_len: int = 4096,
    gpu_memory_utilization: float = 0.75,
    hf_token: str | None = None,
    dry_run: bool = False,
) -> Path:
    """Synthesize master_audio.wav using Orpheus TTS (sole TTS engine; quantized 4-bit fallback only)."""
    narration_lines = collect_narration_beats(scenes)
    if not narration_lines:
        raise ValueError("scenes.json contains no narration_text/text lines for Orpheus TTS.")

    hf_authed = configure_hf_auth(token=hf_token, dry_run=dry_run)
    if dry_run:
        auth_note = "hf_auth=on" if hf_authed else "hf_auth=off"
        print(
            f"[DRY RUN] Would synthesize {len(narration_lines)} tagged narration line(s) via Orpheus TTS "
            f"(model={model_id}, quant_fallback={quant_model_id}, dtype={dtype}, max_model_len={max_model_len}, "
            f"gpu_memory_utilization={gpu_memory_utilization}, {auth_note}, voice={voice}, repetition_penalty={repetition_penalty})."
        )
        return out_wav

    from orpheus_tts import OrpheusModel  # type: ignore[import-not-found]
    import wave

    total_lines = len(narration_lines)
    auth_note = "HF auth on" if hf_authed else "no HF token"
    report_progress(
        f"Orpheus TTS: loading {model_id} (dtype={dtype}, max_model_len={max_model_len}, gpu_mem={gpu_memory_utilization}, {auth_note}, {total_lines} lines)",
        dry_run=dry_run,
    )
    active_model = model_id
    engine: Any = None
    try:
        try:
            engine = _instantiate_orpheus_model(
                OrpheusModel,
                model_name=active_model,
                dtype=dtype,
                max_model_len=max_model_len,
                gpu_memory_utilization=gpu_memory_utilization,
            )
        except Exception as load_exc:
            print(f"Warning: Orpheus '{active_model}' failed ({load_exc}); trying quantized fallback '{quant_model_id}'...")
            report_progress(
                f"Orpheus TTS: switching to 4-bit fallback {quant_model_id} (dtype={dtype}, max_model_len={max_model_len}, gpu_mem={gpu_memory_utilization})",
                dry_run=dry_run,
            )
            active_model = quant_model_id
            engine = _instantiate_orpheus_model(
                OrpheusModel,
                model_name=active_model,
                dtype=dtype,
                max_model_len=max_model_len,
                gpu_memory_utilization=gpu_memory_utilization,
            )

        out_wav.parent.mkdir(parents=True, exist_ok=True)
        pcm_chunks: list[bytes] = []
        report_progress(f"Orpheus TTS: synthesizing 0/{total_lines} lines (voice={voice})", dry_run=dry_run)
        with _persistent_orpheus_asyncio_loop(per_line_timeout=180.0) as async_errors:
            for line_idx, line in enumerate(narration_lines, start=1):
                syn_tokens = engine.generate_speech(
                    prompt=line,
                    voice=voice,
                    repetition_penalty=repetition_penalty,
                    request_id=f"req-{line_idx:04d}",
                )
                line_chunks = _collect_line_audio_chunks(
                    syn_tokens,
                    errors=async_errors,
                    timeout_sec=180.0,
                )
                pcm_chunks.extend(line_chunks)
                if line_idx % 10 == 0 or line_idx == total_lines:
                    report_progress(f"Orpheus TTS: synthesized {line_idx}/{total_lines} lines", dry_run=dry_run)

        with wave.open(str(out_wav), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(24000)
            for chunk in pcm_chunks:
                wf.writeframes(chunk)

        print(f"Synthesized Orpheus TTS ({active_model}, voice={voice}, repetition_penalty={repetition_penalty}) -> {out_wav}")
        report_progress(f"Orpheus TTS: complete ({active_model}, {total_lines} lines)", dry_run=dry_run)
        return out_wav
    finally:
        if engine is not None:
            local_engine = engine
            engine = None
            release_orpheus_vllm(local_engine)


def assemble_final_1080p(
    segment_paths: list[Path],
    audio_path: Path | None,
    final_mp4: Path,
    *,
    dry_run: bool = False,
) -> Path:
    """Concatenate rendered 1080p segments and mux Orpheus TTS audio."""
    if dry_run:
        print(f"[DRY RUN] Would concat {len(segment_paths)} segments and mux {audio_path or '(no audio)'} -> {final_mp4}")
        return final_mp4

    concat_list = final_mp4.parent / "concat_list.txt"
    concat_list.write_text("\n".join(f"file '{p.resolve()}'" for p in segment_paths) + "\n", encoding="utf-8")
    cmd = ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_list)]
    if audio_path and audio_path.exists():
        cmd.extend(["-i", str(audio_path), "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest"])
    else:
        cmd.extend(["-c:v", "copy"])
    cmd.append(str(final_mp4))
    subprocess.run(cmd, check=True)
    return final_mp4


def main() -> int:
    parser = argparse.ArgumentParser(description="Kaggle T4 x2 hybrid render worker for The Curiosity Catalogue.")
    parser.add_argument("--input-dir", type=Path, default=Path("/kaggle/input/curiosity-job-input"))
    parser.add_argument("--output-dir", type=Path, default=Path("/kaggle/working/output"))
    parser.add_argument("--model-id", default=DEFAULT_IMAGE_MODEL)
    parser.add_argument("--video-model-id", default=DEFAULT_VIDEO_MODEL)
    parser.add_argument("--orpheus-model", default=DEFAULT_ORPHEUS_MODEL)
    parser.add_argument("--orpheus-quant-model", default=DEFAULT_ORPHEUS_QUANT_MODEL)
    parser.add_argument("--orpheus-voice", default=DEFAULT_ORPHEUS_VOICE)
    parser.add_argument("--repetition-penalty", type=float, default=DEFAULT_ORPHEUS_REPETITION_PENALTY)
    parser.add_argument("--dry-run", action="store_true", help="Plan and validate without GPU generation")
    args = parser.parse_args()

    meta, scenes = load_scenes_plan(args.input_dir)
    set_progress_context(topic=str(meta.get("progress_topic") or ""), dry_run=args.dry_run)
    hf_authed = configure_hf_auth(meta=meta, dry_run=args.dry_run)
    style_lock = str(meta.get("style_lock") or "")
    est_min = float(meta.get("estimated_duration_minutes") or max(1.0, len(scenes) * 3.0 / 60.0))
    max_anim = compute_max_animated(est_min)
    anim_count = sum(1 for sc in scenes if sc.get("animate"))
    if anim_count > max_anim:
        raise ValueError(
            f"scenes.json exceeds dynamic animate budget: {anim_count} animated > max_animated={max_anim} "
            f"(estimated_duration_minutes={est_min:.2f})"
        )

    print(
        f"Loaded {len(scenes)} scenes | est_duration={est_min:.2f}m | "
        f"max_animated={max_anim} | animate=true: {anim_count} | static: {len(scenes) - anim_count} | "
        f"tts=orpheus ({args.orpheus_voice})"
    )

    try:
        report_progress(f"Startup: loaded {len(scenes)} scenes ({anim_count} animated)", dry_run=args.dry_run)
        frames_dir = args.output_dir / "frames"
        clips_dir = args.output_dir / "clips"
        segs_dir = args.output_dir / "segments"
        args.output_dir.mkdir(parents=True, exist_ok=True)
        segs_dir.mkdir(parents=True, exist_ok=True)

        # Fail fast on missing Orpheus package/narration BEFORE heavy GPU frame generation.
        ensure_orpheus_installed(dry_run=args.dry_run)
        audio_path = synthesize_audio_orpheus(
            scenes,
            args.output_dir / "master_audio_orpheus.wav",
            model_id=args.orpheus_model,
            quant_model_id=args.orpheus_quant_model,
            voice=args.orpheus_voice,
            repetition_penalty=args.repetition_penalty,
            dtype="half",
            hf_token=resolve_hf_token(meta) if hf_authed else None,
            dry_run=args.dry_run,
        )
        print(f"Audio engine: orpheus ({args.orpheus_model}, voice={args.orpheus_voice})")

        frame_paths = generate_static_frames(scenes, style_lock, frames_dir, model_id=args.model_id, dry_run=args.dry_run)
        generated_clips = generate_animated_clips(scenes, frames_dir, clips_dir, video_model_id=args.video_model_id, dry_run=args.dry_run)

        report_progress(f"FFmpeg: assembling {len(scenes)} scenes to 1080p", dry_run=args.dry_run)
        seg_paths: list[Path] = []
        for idx, (sc, frame_path) in enumerate(zip(scenes, frame_paths), start=1):
            sid = int(sc.get("scene_id") or sc.get("beat_id") or idx)
            clip_path = generated_clips.get(sid) if sc.get("animate") else None
            out_seg = segs_dir / f"seg_{sid:03d}.mp4"
            dur = float(sc.get("duration_sec") or 3.0)
            cmd = build_scene_ffmpeg_cmd(scene=sc, frame_path=frame_path, clip_path=clip_path, duration_sec=dur, out_seg=out_seg)
            if not args.dry_run:
                subprocess.run(cmd, check=True)
            seg_paths.append(out_seg)

        final_mp4 = assemble_final_1080p(seg_paths, audio_path, args.output_dir / "final_1080p.mp4", dry_run=args.dry_run)
        report_progress(f"Finish: {final_mp4.name} ready ({len(scenes)} scenes, {len(generated_clips)} SVD clips)", dry_run=args.dry_run)
        return 0
    except Exception as exc:
        report_progress(f"ERROR: {type(exc).__name__}: {str(exc)[:200]}", dry_run=args.dry_run)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
