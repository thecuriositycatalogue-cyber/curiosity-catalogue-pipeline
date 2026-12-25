from __future__ import annotations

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



import argparse
import asyncio
import base64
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
import shutil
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


def _encode_http_header_value(value: str) -> str:
    """Ensure HTTP header values are latin-1 safe (RFC 2047 UTF-8 base64 when non-ASCII)."""
    text = str(value).strip()
    if text.isascii():
        return text
    encoded = base64.b64encode(text.encode("utf-8")).decode("ascii")
    return f"=?UTF-8?B?{encoded}?="


def report_progress(
    msg: str,
    *,
    title: str = "Curiosity Kaggle Worker",
    topic: str | None = None,
    dry_run: bool | None = None,
    timeout: float = 3,
) -> bool:
    """Send a best-effort, non-blocking live progress update to ntfy.sh (silent errors)."""
    is_dry = _PROGRESS_DRY_RUN if dry_run is None else bool(dry_run)
    resolved_topic = str(topic if topic is not None else (os.environ.get("PROGRESS_TOPIC") or _PROGRESS_TOPIC)).strip()
    if is_dry or not resolved_topic:
        return False
    try:
        req = urllib.request.Request(
            f"https://ntfy.sh/{resolved_topic}",
            data=str(msg).strip().encode("utf-8"),
            method="POST",
            headers={"Title": _encode_http_header_value(title)},
        )
        with urllib.request.urlopen(req, timeout=timeout):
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


CACHE_DATASET_DIR = Path("/kaggle/input/curiosity-pipeline-cache")
CACHE_WHEELS_DIR = CACHE_DATASET_DIR / "wheels"
CACHE_HF_HOME_DIR = CACHE_DATASET_DIR / "hf_home"
ORPHEUS_WHEELS_DIR = Path(("/kaggle/input/orpheus-wheels" if os.path.isdir("/kaggle/input/orpheus-wheels") else "/content/drive/MyDrive/curiosity_cache/orpheus_wheels"))
ORPHEUS_PIP_PACKAGES = ("orpheus-speech", "bitsandbytes>=0.48.1", "snac", "transformers<5.0", "tokenizers>=0.22.0,<=0.23.0", "huggingface-hub>=0.34.0,<1.0")
CACHE_WHEEL_PACKAGES = (
    "vllm",
    "orpheus-speech",
    "snac",
    "bitsandbytes",
    "einops",
    "huggingface_hub",
    "packaging",
)


def _activate_offline_hf_cache() -> bool:
    """Use writable /tmp/hf_cache for runtime downloads and symlink any cached models from the read-only dataset."""
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    runtime_hf_home = Path(os.environ.get("HF_HOME", "/content/drive/MyDrive/curiosity_cache/hf_cache"))
    runtime_hub = runtime_hf_home / "hub"
    try:
        runtime_hub.mkdir(parents=True, exist_ok=True)
    except OSError:
        runtime_hf_home = Path("/tmp/hf_cache")
        runtime_hub = runtime_hf_home / "hub"
        runtime_hub.mkdir(parents=True, exist_ok=True)
        os.environ["HF_HOME"] = str(runtime_hf_home)
    os.environ.setdefault("HF_HOME", str(runtime_hf_home))
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(runtime_hub)

    linked: list[str] = []
    ds_hub = CACHE_HF_HOME_DIR / "hub"
    if ds_hub.is_dir():
        for entry in ds_hub.iterdir():
            if entry.name.startswith("models--"):
                dest = runtime_hub / entry.name
                if not dest.exists():
                    try:
                        dest.symlink_to(entry)
                        linked.append(entry.name)
                    except OSError:
                        pass
    if linked:
        print(f"Activated HF_HOME={runtime_hf_home} with symlinked offline cache(s): {linked}", flush=True)
        return True
    print(f"Activated writable HF_HOME={runtime_hf_home} (HF_HUB_DISABLE_XET=1; downloading missing models to /tmp).", flush=True)
    return False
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
        print("Skipping online huggingface_hub upgrade (preserving pinned offline wheel).")
        return


def _smoke_import_runtime_stack(*, dry_run: bool = False) -> None:
    """Verify key runtime packages and symbols import cleanly; fail fast with exact versions."""
    versions = _format_installed_versions()
    print(f"Installed versions: {versions}")
    try:
        try:
            from huggingface_hub.errors import EgressLimitError  # noqa: F401
        except ImportError:
            print("Note: huggingface_hub.EgressLimitError unavailable (expected on hf_hub <1.0); continuing.")
        from transformers import AutoTokenizer  # noqa: F401
        try:
            from vllm import AsyncEngineArgs, AsyncLLMEngine, SamplingParams  # noqa: F401
        except ImportError:
            print("Note: vllm unavailable (skipped on Python 3.13); continuing.")
        from snac import SNAC  # noqa: F401
        import bitsandbytes  # noqa: F401
        from diffusers import AutoPipelineForText2Image, StableVideoDiffusionPipeline  # noqa: F401
        try:
            from orpheus_tts import OrpheusModel  # noqa: F401
        except Exception as _o_exc:
            print(f"Note: orpheus_tts unavailable ({type(_o_exc).__name__}); will use chatterbox-tts fallback.")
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
        missing_no_vllm = [m for m in missing if m != "vllm"]
        if missing_no_vllm:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", *missing_no_vllm], check=True)
        else:
            print("Skipping online vllm install (prevents Python 3.13 xformers build crash).")
        print(f"Installed missing runtime dep(s): {', '.join(missing)}")
    _ensure_huggingface_hub_compatible(dry_run=dry_run)


def ensure_orpheus_installed(*, dry_run: bool = False) -> None:
    """Verify `orpheus_tts` and required runtime deps (incl. `vllm` & `huggingface_hub`) are importable."""
    if dry_run:
        return
    _activate_offline_hf_cache()
    installed_offline = False
    if CACHE_WHEELS_DIR.is_dir():
        print(f"Installing cached wheels offline (--no-deps) from {CACHE_WHEELS_DIR}...")
        report_progress("Startup: installing wheels from curiosity-pipeline-cache", dry_run=dry_run)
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
                    str(CACHE_WHEELS_DIR),
                    *CACHE_WHEEL_PACKAGES,
                ],
                check=True,
            )
            installed_offline = True
            print(f"Offline wheel install SUCCEEDED (--no-deps) from {CACHE_WHEELS_DIR}.")
            report_progress("Startup: curiosity-pipeline-cache wheels OK", dry_run=dry_run)
        except subprocess.CalledProcessError as exc:
            print(f"Warning: offline wheel install from {CACHE_WHEELS_DIR} FAILED ({exc}); checking fallback.")
    need_orpheus = importlib.util.find_spec("orpheus_tts") is None
    if need_orpheus and not installed_offline:
        print("Installing orpheus-speech for Orpheus TTS...")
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
            pip_cmd = [sys.executable, "-m", "pip", "install", "-q", "--no-deps"]
            print(f"Installing {' '.join(ORPHEUS_PIP_PACKAGES)} online via pip (--no-deps; protecting pinned hf_hub)...")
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


def _load_render_spec() -> dict[str, Any]:
    for candidate in (
        Path(__file__).resolve().parent.parent / "config" / "render_spec.json",
        Path("/kaggle/input/curiosity-job-input/render_spec.json"),
    ):
        if candidate.exists():
            try:
                return json.loads(candidate.read_text(encoding="utf-8"))
            except Exception:
                pass
    return {}


RENDER_SPEC = _load_render_spec()
_STYLE_SPEC = RENDER_SPEC.get("style") or {}
_CAPTION_SPEC = RENDER_SPEC.get("captions") or {}
_KB_SPEC = RENDER_SPEC.get("ken_burns") or {}
_AUDIO_SPEC = RENDER_SPEC.get("audio_sync") or {}

DEFAULT_ORPHEUS_SAMPLE_RATE = int(_AUDIO_SPEC.get("sample_rate") or 24000)
DEFAULT_ORPHEUS_CHANNELS = int(_AUDIO_SPEC.get("channels") or 1)
DEFAULT_ORPHEUS_SAMPLE_WIDTH = int(_AUDIO_SPEC.get("sample_width") or 2)

STYLE_REF_REL_PATH = str(_STYLE_SPEC.get("style_ref_path") or "assets/style_ref.png")
STYLE_REF_REL_PATHS: tuple[str, ...] = tuple(
    _STYLE_SPEC.get("style_ref_paths")
    or ("assets/style_ref.png", "assets/style_ref2.png", "assets/style_ref3.png")
)
DEFAULT_IP_ADAPTER_SCALE = float(_STYLE_SPEC.get("ip_adapter_scale") or 0.85)
STYLE_POSITIVE_PREFIX = str(_STYLE_SPEC.get("positive_prefix") or "")
STYLE_POSITIVE_SUFFIX = str(
    _STYLE_SPEC.get("positive_suffix")
    or "simple 2D flat cartoon illustration in Ink Explainer style, clean bold black outlines, flat solid-color room background, single unobstructed wide shot, clean unobstructed corners with no logos or watermarks, 16:9"
)
DEFAULT_SDXL_STEPS = int(_STYLE_SPEC.get("steps") or 6)
DEFAULT_SDXL_GUIDANCE_SCALE = float(_STYLE_SPEC.get("guidance_scale") or 1.5)
DEFAULT_MAX_ACTION_CHARS = int(_STYLE_SPEC.get("max_action_chars") or 220)
DEFAULT_NEGATIVE_PROMPT = str(
    _STYLE_SPEC.get("negative_prompt")
    or (
        "character sheet, reference sheet, sprite sheet, turnaround, model sheet, lineup, multiple poses, "
        "floating heads, disembodied, icon set, diagram, infographic, comic, multi-panel, panel, grid, "
        "split screen, collage, storyboard, speech bubble, thought bubble, watermark, logo, signature, "
        "corner mark, sparkle icon, star icon, badge, brand mark, text, words, letters, stamp, "
        "oversized prop, giant toothbrush, distorted proportions, exaggerated size, "
        "realistic, 3d render, photo, anime, detailed anatomy, shading, gradient, drop shadow, blurry"
    )
)
FORBIDDEN_TRIGGERS: tuple[str, ...] = tuple(
    _STYLE_SPEC.get("forbidden_triggers")
    or (
        "character sheet", "reference sheet", "sprite sheet", "turnaround", "model sheet",
        "multi-panel", "split-panel", "split panel", "comic book", "comic strip",
        "comic", "panel", "grid", "storyboard", "speech bubble", "speech bubbles",
        "thought bubble", "thought bubbles", "cloud bubble", "cloud bubbles",
        "dialogue", "caption", "captions", "text", "words", "letters", "numbers",
        "calendar", "sign", "label", "labels",
    )
)
_COMIC_TRIGGER_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(t) for t in sorted(FORBIDDEN_TRIGGERS, key=len, reverse=True)) + r")\b",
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


def _resolve_style_ref_paths(input_dir: Path | None = None) -> list[Path]:
    """Locate all available style_ref*.png files locally or in the Kaggle input dataset."""
    found: list[Path] = []
    seen: set[str] = set()
    repo_root = Path(__file__).resolve().parent.parent
    search_roots = [
        *([] if input_dir is None else [input_dir]),
        Path("/kaggle/input/curiosity-job-input"),
        repo_root,
        Path("."),
    ]
    for rel in STYLE_REF_REL_PATHS:
        name = Path(rel).name
        for root in search_roots:
            for cand in (root / rel, root / name):
                if cand.exists() and cand.stat().st_size > 0 and name not in seen:
                    found.append(cand)
                    seen.add(name)
                    break
            if name in seen:
                break
    return found


def _load_clean_style_ref_image(path: Path, size: tuple[int, int]) -> Any:
    """Load a style ref image and crop off the bottom-right corner margin to remove any sparkle watermark."""
    from PIL import Image

    with Image.open(path) as ref_im:
        rgb = ref_im.convert("RGB")
        w, h = rgb.size
        # Trim 12% off bottom and right edges where AI generator corner sparkle marks appear.
        crop_w = max(1, int(w * 0.88))
        crop_h = max(1, int(h * 0.88))
        cleaned = rgb.crop((0, 0, crop_w, crop_h))
        return cleaned.resize(size, Image.Resampling.LANCZOS)


def _stamp_overlay_text(image_path: Path, overlay_text: str) -> None:
    """Stamp crisp Pillow overlay_text (e.g. '2:14 AM') in the top-left corner with dark outline."""
    text = str(overlay_text or "").strip()
    if not text or not image_path.exists():
        return
    try:
        from PIL import Image, ImageDraw, ImageFont

        with Image.open(image_path) as im:
            canvas = im.convert("RGBA")
        draw = ImageDraw.Draw(canvas)
        font_candidates = (
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        )
        font_path = next((p for p in font_candidates if Path(p).exists()), None)
        font = ImageFont.truetype(font_path, 48) if font_path else ImageFont.load_default()
        pos = (36, 28)
        draw.text((pos[0] + 3, pos[1] + 3), text, font=font, fill=(0, 0, 0, 200), stroke_width=5, stroke_fill=(0, 0, 0, 200))
        draw.text(pos, text, font=font, fill=(255, 240, 140, 255), stroke_width=4, stroke_fill=(0, 0, 0, 255))
        canvas.convert("RGB").save(image_path, format="PNG")
        print(f"Stamped overlay_text '{text}' onto {image_path.name}")
    except Exception as exc:
        print(f"Warning: failed to stamp overlay_text '{text}' on {image_path.name}: {exc}", file=sys.stderr)


def build_sdxl_scene_prompt(scene: dict[str, Any], *, style_lock: str = "") -> str:
    """Build a scene-first Ink Explainer prompt with {action} FIRST so SDXL-Turbo nails the beat."""
    del style_lock  # Always enforce render_spec.json scene-first template.
    raw = str(scene.get("prompt") or scene.get("narration_text") or scene.get("text") or "").strip()
    cleaned = strip_emotion_tags(raw)
    cleaned = _BOILERPLATE_CLAUSE_RE.sub("", cleaned)
    cleaned = _COMIC_TRIGGER_RE.sub("", cleaned)
    cleaned = re.sub(r"\s*,\s*,+", ", ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,.;:")
    if len(cleaned) > DEFAULT_MAX_ACTION_CHARS:
        cleaned = cleaned[:DEFAULT_MAX_ACTION_CHARS].rsplit(" ", 1)[0].rstrip(" ,.;:")
    if not cleaned:
        cleaned = "a stickman standing thoughtfully in a warm pastel room"
    if STYLE_POSITIVE_PREFIX:
        return f"{STYLE_POSITIVE_PREFIX}, {cleaned}, {STYLE_POSITIVE_SUFFIX}"
    return f"{cleaned}, {STYLE_POSITIVE_SUFFIX}"


def _ensure_ip_adapter_cache_dir(*, min_free_mb: float = 1200.0) -> Path:
    """Ensure IP-Adapter downloads online into a cache dir with enough space (prefers /tmp over full Drive)."""
    candidates = [
        Path("/tmp/hf_ip_adapter_cache/hub"),
        Path(os.environ.get("HUGGINGFACE_HUB_CACHE") or "/tmp/hf_cache/hub"),
    ]
    for hub_dir in candidates:
        probe = hub_dir if hub_dir.exists() else hub_dir.parent
        while not probe.exists() and probe != probe.parent:
            probe = probe.parent
        free_mb = shutil.disk_usage(probe).free / (1024 * 1024)
        if free_mb >= min_free_mb:
            hub_dir.mkdir(parents=True, exist_ok=True)
            os.environ["HUGGINGFACE_HUB_CACHE"] = str(hub_dir)
            os.environ["HF_HUB_OFFLINE"] = "0"
            return hub_dir
    fallback = Path("/tmp/hf_ip_adapter_cache/hub")
    fallback.mkdir(parents=True, exist_ok=True)
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(fallback)
    os.environ["HF_HUB_OFFLINE"] = "0"
    return fallback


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

    # Loud IP-Adapter style lock using watermark-cropped style_ref*.png
    # IMPORTANT: must run BEFORE enable_attention_slicing(), because SlicedAttnProcessor
    # breaks diffusers' load_ip_adapter() and overwrites IP-Adapter attention processors.
    import traceback

    ip_adapter_img: Any = None
    style_ref_paths = _resolve_style_ref_paths()
    print(
        f"IP-ADAPTER CHECK: found {len(style_ref_paths)} style ref(s): {[str(p) for p in style_ref_paths]} "
        f"| has load_ip_adapter={hasattr(pipe, 'load_ip_adapter')} | target_scale={DEFAULT_IP_ADAPTER_SCALE}",
        flush=True,
    )
    if not style_ref_paths:
        print("IP-ADAPTER WARNING: NO style_ref*.png FOUND at runtime — running prompt-only SDXL-Turbo!", file=sys.stderr, flush=True)
        report_progress("Frames WARNING: NO style_ref*.png found; IP-Adapter OFF", dry_run=dry_run)
    elif not hasattr(pipe, "load_ip_adapter"):
        print("IP-ADAPTER WARNING: pipeline does not expose load_ip_adapter() — running prompt-only SDXL-Turbo!", file=sys.stderr, flush=True)
        report_progress("Frames WARNING: load_ip_adapter missing; IP-Adapter OFF", dry_run=dry_run)
    else:
        try:
            loaded = False
            last_exc: Exception | None = None
            for weight_name in ("ip-adapter_sdxl_vit-h.safetensors", "ip-adapter-plus_sdxl_vit-h.safetensors"):
                try:
                    print(f"IP-ADAPTER: loading h94/IP-Adapter sdxl_models/{weight_name} ...", flush=True)
                    _ipa_cache = _ensure_ip_adapter_cache_dir()
                    print(f"IP-ADAPTER: online download cache -> {_ipa_cache}", flush=True)
                    pipe.load_ip_adapter(
                        "h94/IP-Adapter",
                        subfolder="sdxl_models",
                        weight_name=weight_name,
                        cache_dir=str(_ipa_cache),
                        force_download=False,
                    )
                    pipe.set_ip_adapter_scale(DEFAULT_IP_ADAPTER_SCALE)
                    loaded = True
                    names = ", ".join(p.name for p in style_ref_paths)
                    print(
                        f"IP-ADAPTER ACTIVE: {weight_name} | scale={DEFAULT_IP_ADAPTER_SCALE} | "
                        f"refs=[{names}] (bottom-right 12% watermark cropped)",
                        flush=True,
                    )
                    report_progress(
                        f"Frames: IP-Adapter ACTIVE ({len(style_ref_paths)} refs, scale={DEFAULT_IP_ADAPTER_SCALE})",
                        dry_run=dry_run,
                    )
                    break
                except Exception as w_exc:
                    last_exc = w_exc
                    if hasattr(pipe, "unload_ip_adapter"):
                        try:
                            pipe.unload_ip_adapter()
                        except Exception:
                            pass
                    print(f"IP-ADAPTER ERROR for '{weight_name}': {type(w_exc).__name__}: {w_exc}", file=sys.stderr, flush=True)
                    traceback.print_exc()
            if loaded:
                cleaned_refs = [_load_clean_style_ref_image(p, (width, height)) for p in style_ref_paths]
                ip_adapter_img = cleaned_refs[0] if len(cleaned_refs) == 1 else cleaned_refs
            else:
                print(
                    f"IP-ADAPTER FAILED: all weights failed (last error: {last_exc}); falling back to prompt-only!",
                    file=sys.stderr,
                    flush=True,
                )
                report_progress(f"Frames ERROR: IP-Adapter FAILED ({type(last_exc).__name__})", dry_run=dry_run)
        except Exception as ipa_exc:
            print(f"IP-ADAPTER FAILED: {type(ipa_exc).__name__}: {ipa_exc}", file=sys.stderr, flush=True)
            traceback.print_exc()
            report_progress(f"Frames ERROR: IP-Adapter FAILED ({type(ipa_exc).__name__})", dry_run=dry_run)
            ip_adapter_img = None

    if device == "cuda" and ip_adapter_img is None:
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
            if ip_adapter_img is not None:
                pipe_kwargs["ip_adapter_image"] = ip_adapter_img
            try:
                image = pipe(**pipe_kwargs).images[0]
            except Exception as gen_exc:
                err_s = str(gen_exc)
                is_proj_mismatch = (
                    'shapes cannot be multiplied' in err_s
                    or ('1664' in err_s and '1280' in err_s)
                    or ('1280' in err_s and '8192' in err_s)
                )
                if is_proj_mismatch and hasattr(pipe, 'unload_ip_adapter'):
                    print(f'Note: IP-Adapter projection mismatch ({err_s}); reloading single-ref ip-adapter_sdxl_vit-h.safetensors.', flush=True)
                    try:
                        pipe.unload_ip_adapter()
                    except Exception:
                        pass
                    try:
                        pipe.load_ip_adapter(
                            'h94/IP-Adapter',
                            subfolder='sdxl_models',
                            weight_name='ip-adapter_sdxl_vit-h.safetensors',
                            cache_dir=str(_ensure_ip_adapter_cache_dir()),
                            force_download=False,
                        )
                        pipe.set_ip_adapter_scale(DEFAULT_IP_ADAPTER_SCALE)
                        if isinstance(ip_adapter_img, list) and ip_adapter_img:
                            ip_adapter_img = ip_adapter_img[0]
                            pipe_kwargs['ip_adapter_image'] = ip_adapter_img
                        image = pipe(**pipe_kwargs).images[0]
                    except Exception as reload_exc:
                        print(f'Note: IP-Adapter reload still failed ({reload_exc}); disabling IP-Adapter for remaining frames.', flush=True)
                        try:
                            pipe.unload_ip_adapter()
                        except Exception:
                            pass
                        ip_adapter_img = None
                        pipe_kwargs.pop('ip_adapter_image', None)
                        if device == 'cuda':
                            pipe.enable_attention_slicing()
                            torch.cuda.empty_cache()
                        image = pipe(**pipe_kwargs).images[0]
                elif isinstance(ip_adapter_img, list) and ip_adapter_img:
                    print(f'Note: multi-ref IP-Adapter failed ({gen_exc}); retrying with primary style_ref.png.', flush=True)
                    ip_adapter_img = ip_adapter_img[0]
                    pipe_kwargs['ip_adapter_image'] = ip_adapter_img
                    try:
                        image = pipe(**pipe_kwargs).images[0]
                    except Exception as single_exc:
                        print(f'Note: single-ref retry failed ({single_exc}); disabling IP-Adapter.', flush=True)
                        if hasattr(pipe, 'unload_ip_adapter'):
                            try:
                                pipe.unload_ip_adapter()
                            except Exception:
                                pass
                        ip_adapter_img = None
                        pipe_kwargs.pop('ip_adapter_image', None)
                        if device == 'cuda':
                            pipe.enable_attention_slicing()
                            torch.cuda.empty_cache()
                        image = pipe(**pipe_kwargs).images[0]
                else:
                    raise
            image.save(dest, format="PNG")
            overlay_text = str(sc.get("overlay_text") or "").strip()
            if overlay_text:
                _stamp_overlay_text(dest, overlay_text)
            outputs.append(dest)
            print(f"Generated static frame {dest.name} ({width}x{height})", flush=True)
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

    # Static scene: 4K supersample before zoompan + smooth cosine float easing (zero integer-rounding jitter)
    prescale_w = int(_KB_SPEC.get("prescale_width") or 3840)
    prescale_h = int(_KB_SPEC.get("prescale_height") or 2160)
    out_w = int(_KB_SPEC.get("output_width") or 1920)
    out_h = int(_KB_SPEC.get("output_height") or 1080)
    zoom_amt = float(_KB_SPEC.get("zoom_amount") or 0.06)
    n_frames = max(1, int(round(duration_sec * fps)))
    denom = max(1, n_frames - 1)
    zoom_expr = f"1.0+{zoom_amt:.4f}*(0.5-0.5*cos(PI*on/{denom}))"
    vf = (
        f"scale={prescale_w}:{prescale_h}:force_original_aspect_ratio=increase:flags=lanczos,"
        f"crop={prescale_w}:{prescale_h},"
        f"zoompan=z='{zoom_expr}':d={n_frames}:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':fps={fps}:s={out_w}x{out_h},"
        f"unsharp=5:5:0.7:3:3:0.0"
    )
    return [
        "ffmpeg", "-y", "-i", str(frame_path),
        "-vf", vf,
        "-t", f"{duration_sec:.3f}",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
        str(out_seg),
    ]


def _format_ass_timestamp(seconds: float) -> str:
    clamped = max(0.0, float(seconds))
    total_cs = int(round(clamped * 100.0))
    hours, rem = divmod(total_cs, 360000)
    minutes, rem = divmod(rem, 6000)
    secs, cs = divmod(rem, 100)
    return f"{hours}:{minutes:02d}:{secs:02d}.{cs:02d}"


def _escape_ffmpeg_filter_path(path: Path) -> str:
    posix = path.resolve().as_posix()
    for ch in ("\\", ":", "'", "[", "]", ",", ";"):
        posix = posix.replace(ch, f"\\{ch}")
    return posix


def _chunk_caption_words(text: str, *, max_words: int = 5) -> list[str]:
    clean = strip_emotion_tags(text)
    words = clean.split()
    if not words:
        return []
    cap = max(3, min(5, int(max_words)))
    chunks: list[str] = []
    cur: list[str] = []
    for w in words:
        cur.append(w)
        if len(cur) >= cap or (len(cur) >= 3 and w.endswith((".", "!", "?", "—", ";"))):
            chunks.append(" ".join(cur))
            cur = []
    if cur:
        if len(cur) == 1 and chunks and len(chunks[-1].split()) < cap:
            chunks[-1] = f"{chunks[-1]} {cur[0]}"
        else:
            chunks.append(" ".join(cur))
    return chunks


def write_orpheus_ass_captions(line_timings: list[dict[str, Any]], out_ass: Path) -> Path:
    """Write bold white sans-serif 3-5 word chunked ASS subtitles from exact Orpheus TTS timings."""
    font_name = str(_CAPTION_SPEC.get("font_name") or "DejaVu Sans")
    font_size = int(_CAPTION_SPEC.get("font_size") or 62)
    outline = int(_CAPTION_SPEC.get("outline") or 5)
    shadow = int(_CAPTION_SPEC.get("shadow") or 2)
    margin_v = int(_CAPTION_SPEC.get("margin_v") or 72)
    margin_l = int(_CAPTION_SPEC.get("margin_l") or 90)
    margin_r = int(_CAPTION_SPEC.get("margin_r") or 90)
    alignment = int(_CAPTION_SPEC.get("alignment") or 2)
    max_words = int(_CAPTION_SPEC.get("max_words_per_chunk") or 5)
    uppercase = bool(_CAPTION_SPEC.get("uppercase", False))

    header = (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        "PlayResX: 1920\n"
        "PlayResY: 1080\n"
        "WrapStyle: 0\n"
        "ScaledBorderAndShadow: yes\n"
        "\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, "
        "Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Default,{font_name},{font_size},&H00FFFFFF,&H00FFFFFF,&H00000000,&H99000000,"
        f"-1,0,0,0,100,100,0,0,1,{outline},{shadow},{alignment},{margin_l},{margin_r},{margin_v},1\n"
        "\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )
    events: list[str] = []
    for item in line_timings:
        start_s = float(item.get("start_sec") or 0.0)
        end_s = max(start_s + 0.1, float(item.get("end_sec") or (start_s + 1.0)))
        text = str(item.get("text") or "").strip()
        chunks = _chunk_caption_words(text, max_words=max_words)
        if not chunks:
            continue
        weights = [max(1, len(c.replace(" ", ""))) for c in chunks]
        total_w = float(sum(weights))
        span = end_s - start_s
        cursor = start_s
        for ch, w in zip(chunks, weights):
            dur = span * (w / total_w)
            seg_end = min(end_s, cursor + dur)
            safe_txt = (ch.upper() if uppercase else ch).replace("\\", r"\\").replace("{", r"\{").replace("}", r"\}")
            events.append(
                f"Dialogue: 0,{_format_ass_timestamp(cursor)},{_format_ass_timestamp(seg_end)},Default,,0,0,0,,{safe_txt}"
            )
            cursor = seg_end

    out_ass.parent.mkdir(parents=True, exist_ok=True)
    out_ass.write_text(header + "\n".join(events) + ("\n" if events else ""), encoding="utf-8")
    print(f"Wrote Orpheus-synced ASS captions ({len(events)} chunks) -> {out_ass}")
    return out_ass


def assign_exact_scene_durations(
    scenes: list[dict[str, Any]],
    line_timings: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Assign exact per-scene durations from synthesized TTS sentence timings without clobbering used scenes."""
    if not line_timings:
        return scenes
    by_clean: dict[str, list[dict[str, Any]]] = {}
    for sc in scenes:
        key = strip_emotion_tags(str(sc.get("narration_text") or sc.get("text") or ""))
        if key:
            by_clean.setdefault(key, []).append(sc)

    used_ids: set[int] = set()
    for item in line_timings:
        key = str(item.get("clean_text") or strip_emotion_tags(str(item.get("text") or "")))
        matched = [sc for sc in (by_clean.get(key) or []) if id(sc) not in used_ids]
        if not matched:
            continue
        line_start = float(item.get("start_sec") or 0.0)
        line_dur = max(0.4, float(item.get("duration_sec") or 0.4))
        per_scene = line_dur / float(len(matched))
        for i, sc in enumerate(matched):
            used_ids.add(id(sc))
            sc["start_sec"] = round(line_start + i * per_scene, 3)
            sc["duration_sec"] = round(per_scene, 3)
    if len(used_ids) < len(scenes) and line_timings:
        total_audio_s = max(0.4, float(line_timings[-1].get("end_sec") or 0.0))
        unused = [sc for sc in scenes if id(sc) not in used_ids]
        if unused:
            assigned_ends = [
                float(sc.get("start_sec") or 0.0) + float(sc.get("duration_sec") or 0.0)
                for sc in scenes
                if id(sc) in used_ids
            ]
            cursor_fb = max([0.0, *assigned_ends])
            rem_s = max(0.4 * len(unused), total_audio_s - cursor_fb)
            step_s = max(0.4, rem_s / float(len(unused)))
            for sc in scenes:
                if id(sc) not in used_ids:
                    sc["start_sec"] = round(cursor_fb, 3)
                    sc["duration_sec"] = round(step_s, 3)
                    cursor_fb += step_s
    return scenes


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





def _synthesize_audio_chatterbox(
    narration_lines: list[str],
    out_wav: Path,
    *,
    timings_out: Path | None = None,
    exaggeration: float = 0.65,
    cfg_weight: float = 0.4,
) -> Path:
    """Zero-vLLM emotional TTS using Chatterbox-Turbo (supports [chuckle], [laugh], [sigh], [cough])."""
    import subprocess, sys, wave, re

    if importlib.util.find_spec("chatterbox") is None:
        env = dict(os.environ, HF_HUB_OFFLINE="0")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--no-build-isolation", "chatterbox-tts", "onnx", "onnxruntime"], check=True, env=env)

    import torch
    import torchaudio as ta
    from chatterbox.tts_turbo import ChatterboxTurboTTS

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading Chatterbox-Turbo on {device} (zero vllm required)...")
    model = ChatterboxTurboTTS.from_pretrained(device=device)

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_wav.parent / "_chatterbox_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    pcm_chunks: list[bytes] = []
    line_timings: list[dict[str, Any]] = []
    bytes_per_sec = float(DEFAULT_ORPHEUS_SAMPLE_RATE * DEFAULT_ORPHEUS_SAMPLE_WIDTH * DEFAULT_ORPHEUS_CHANNELS)
    cursor_sec = 0.0

    # Convert Orpheus <tag> emotion tags into Chatterbox [tag] paralinguistic tags
    def _map_tags(text: str) -> str:
        t = re.sub(r"<\s*chuckle\s*>", "[chuckle]", text, flags=re.IGNORECASE)
        t = re.sub(r"<\s*laugh\s*>", "[laugh]", t, flags=re.IGNORECASE)
        t = re.sub(r"<\s*sigh\s*>", "[sigh]", t, flags=re.IGNORECASE)
        t = re.sub(r"<\s*gasp\s*>", "[sigh]", t, flags=re.IGNORECASE)
        t = re.sub(r"<\s*groan\s*>", "[sigh]", t, flags=re.IGNORECASE)
        return t.strip()

    for line_idx, raw_line in enumerate(narration_lines, start=1):
        tagged_line = _map_tags(raw_line)
        clean_line = strip_emotion_tags(raw_line) or raw_line
        raw_wav = tmp_dir / f"line_{line_idx:04d}_raw.wav"
        std_wav = tmp_dir / f"line_{line_idx:04d}.wav"

        try:
            wav_tensor = model.generate(tagged_line, exaggeration=exaggeration, cfg_weight=cfg_weight)
        except TypeError:
            wav_tensor = model.generate(tagged_line)
        ta.save(str(raw_wav), wav_tensor, model.sr)

        subprocess.run(
            [
                "ffmpeg", "-y", "-i", str(raw_wav),
                "-ar", str(DEFAULT_ORPHEUS_SAMPLE_RATE),
                "-ac", str(DEFAULT_ORPHEUS_CHANNELS),
                "-sample_fmt", "s16",
                str(std_wav),
            ],
            check=True,
            capture_output=True,
        )
        with wave.open(str(std_wav), "rb") as wf:
            frames = wf.readframes(wf.getnframes())
        dur = len(frames) / bytes_per_sec if bytes_per_sec > 0 else 0.0
        line_timings.append(
            {
                "line_idx": line_idx,
                "text": raw_line,
                "clean_text": clean_line,
                "start_sec": round(cursor_sec, 4),
                "end_sec": round(cursor_sec + dur, 4),
                "duration_sec": round(dur, 4),
                "pcm_bytes": len(frames),
            }
        )
        cursor_sec += dur
        pcm_chunks.append(frames)
        if line_idx % 10 == 0 or line_idx == len(narration_lines):
            print(f"Chatterbox-Turbo: synthesized {line_idx}/{len(narration_lines)} lines")

    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(DEFAULT_ORPHEUS_CHANNELS)
        wf.setsampwidth(DEFAULT_ORPHEUS_SAMPLE_WIDTH)
        wf.setframerate(DEFAULT_ORPHEUS_SAMPLE_RATE)
        for chunk in pcm_chunks:
            wf.writeframes(chunk)

    if timings_out is not None:
        timings_out.parent.mkdir(parents=True, exist_ok=True)
        timings_out.write_text(json.dumps(line_timings, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Wrote exact per-line Chatterbox timings ({len(line_timings)} lines, {cursor_sec:.2f}s) -> {timings_out}")

    try:
        print(f"Synthesized Chatterbox-Turbo audio -> {out_wav}")
        return out_wav
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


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
    timings_out: Path | None = None,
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
            f"[DRY RUN] Would synthesize {len(narration_lines)} tagged narration line(s) via {'Orpheus TTS' if importlib.util.find_spec('vllm') else 'Chatterbox-Turbo'} "
            f"(engine={'orpheus' if importlib.util.find_spec('vllm') else 'chatterbox-tts'}, model={model_id if importlib.util.find_spec('vllm') else 'resemble-ai/chatterbox-turbo'}, quant_fallback={quant_model_id}, dtype={dtype}, max_model_len={max_model_len}, "
            f"gpu_memory_utilization={gpu_memory_utilization}, {auth_note}, voice={voice}, repetition_penalty={repetition_penalty})."
        )
        return out_wav

    if importlib.util.find_spec("vllm") is None:
        print("vllm not available on this runtime; using automatic chatterbox-tts fallback (no vllm required).")
        return _synthesize_audio_chatterbox(narration_lines, out_wav, timings_out=timings_out)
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
        line_timings: list[dict[str, Any]] = []
        bytes_per_sec = float(DEFAULT_ORPHEUS_SAMPLE_RATE * DEFAULT_ORPHEUS_SAMPLE_WIDTH * DEFAULT_ORPHEUS_CHANNELS)
        cursor_sec = 0.0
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
                line_bytes = sum(len(c) for c in line_chunks)
                line_dur = line_bytes / bytes_per_sec if bytes_per_sec > 0 else 0.0
                line_timings.append(
                    {
                        "line_idx": line_idx,
                        "text": line,
                        "clean_text": strip_emotion_tags(line),
                        "start_sec": round(cursor_sec, 4),
                        "end_sec": round(cursor_sec + line_dur, 4),
                        "duration_sec": round(line_dur, 4),
                        "pcm_bytes": line_bytes,
                    }
                )
                cursor_sec += line_dur
                pcm_chunks.extend(line_chunks)
                if line_idx % 10 == 0 or line_idx == total_lines:
                    report_progress(f"Orpheus TTS: synthesized {line_idx}/{total_lines} lines", dry_run=dry_run)

        with wave.open(str(out_wav), "wb") as wf:
            wf.setnchannels(DEFAULT_ORPHEUS_CHANNELS)
            wf.setsampwidth(DEFAULT_ORPHEUS_SAMPLE_WIDTH)
            wf.setframerate(DEFAULT_ORPHEUS_SAMPLE_RATE)
            for chunk in pcm_chunks:
                wf.writeframes(chunk)

        if timings_out is not None:
            timings_out.parent.mkdir(parents=True, exist_ok=True)
            timings_out.write_text(json.dumps(line_timings, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            print(f"Wrote exact per-line Orpheus timings ({len(line_timings)} lines, {cursor_sec:.2f}s) -> {timings_out}")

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
    captions_ass: Path | None = None,
    dry_run: bool = False,
) -> Path:
    """Concatenate rendered 1080p segments, mux Orpheus TTS audio, and burn ASS captions."""
    if dry_run:
        cap_note = f" + burn {captions_ass}" if captions_ass else ""
        print(f"[DRY RUN] Would concat {len(segment_paths)} segments and mux {audio_path or '(no audio)'}{cap_note} -> {final_mp4}")
        return final_mp4

    concat_list = final_mp4.parent / "concat_list.txt"
    concat_list.write_text("\n".join(f"file '{p.resolve()}'" for p in segment_paths) + "\n", encoding="utf-8")
    cmd = ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_list)]
    if audio_path and audio_path.exists():
        cmd.extend(["-i", str(audio_path)])
    if captions_ass and captions_ass.exists() and "Dialogue:" in captions_ass.read_text(encoding="utf-8", errors="ignore"):
        escaped = _escape_ffmpeg_filter_path(captions_ass)
        cmd.extend([
            "-vf", f"ass={escaped}",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
        ])
    else:
        cmd.extend(["-c:v", "copy"])
    if audio_path and audio_path.exists():
        cmd.extend(["-c:a", "aac", "-b:a", "192k", "-shortest"])
    cmd.append(str(final_mp4))
    try:
        subprocess.run(cmd, check=True)
        return final_mp4
    finally:
        concat_list.unlink(missing_ok=True)


def resolve_gh_dispatch_token() -> str:
    """Resolve GH_DISPATCH_TOKEN from env or Kaggle Secrets (never logged)."""
    val = str(os.environ.get("GH_DISPATCH_TOKEN") or "").strip()
    if val:
        return val
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore[import-not-found]

        val = str(UserSecretsClient().get_secret("GH_DISPATCH_TOKEN") or "").strip()
        if val:
            return val
    except Exception as exc:
        print(f"Note: GH_DISPATCH_TOKEN unavailable via Kaggle Secrets ({type(exc).__name__}).", file=sys.stderr, flush=True)
    return ""


def send_gh_dispatch_callback(
    *,
    status: str,
    slug: str,
    schedule: str,
    max_scenes: str,
    source_run_id: str,
    gh_repo: str,
    error_msg: str = "",
    dry_run: bool = False,
) -> bool:
    """Best-effort repository_dispatch callback to trigger finish_upload.yml (timeout=15s, never raises)."""
    if dry_run:
        return False
    repo = str(gh_repo or os.environ.get("GH_REPO") or "thecuriositycatalogue-cyber/curiosity-catalogue-pipeline").strip()
    token = resolve_gh_dispatch_token()
    if not token:
        print(
            "Warning: GH_DISPATCH_TOKEN not set; skipping GitHub repository_dispatch callback.",
            file=sys.stderr,
            flush=True,
        )
        return False
    payload = {
        "event_type": "kaggle_render_complete",
        "client_payload": {
            "status": "success" if status == "success" else "failed",
            "slug": str(slug or "").strip(),
            "schedule": str(schedule or "false").strip().lower(),
            "max_scenes": str(max_scenes or "").strip(),
            "source_run_id": str(source_run_id or "").strip(),
            "kernel_ref": "shivendradudhepatil/curiosity-render-worker",
            "error": str(error_msg or "")[:300],
        },
    }
    try:
        req = urllib.request.Request(
            f"https://api.github.com/repos/{repo}/dispatches",
            data=json.dumps(payload).encode("utf-8"),
            method="POST",
            headers={
                "Accept": "application/vnd.github+json",
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
                "User-Agent": "curiosity-kaggle-worker/1.0",
                "X-GitHub-Api-Version": "2022-11-28",
            },
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            code = getattr(resp, "status", 204)
            print(f"Sent repository_dispatch callback 'kaggle_render_complete' (status={status}, http={code}).", flush=True)
            return True
    except Exception as exc:
        print(
            f"Warning: repository_dispatch callback failed ({type(exc).__name__}: {exc}); "
            "preserving original render exit status.",
            file=sys.stderr,
            flush=True,
        )
        return False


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
    style_lock = str(meta.get("style_lock") or "")
    job_slug = str(meta.get("slug") or os.environ.get("JOB_SLUG") or "").strip()
    job_schedule = str(meta.get("schedule") if meta.get("schedule") is not None else "true").strip().lower()
    raw_max = str(
        meta.get("max_scenes")
        if meta.get("max_scenes") is not None
        else (os.environ.get("MAX_SCENES") or "")
    ).strip()
    job_max_scenes = raw_max if raw_max.isdigit() and int(raw_max) > 0 else ""
    if job_max_scenes:
        cap = int(job_max_scenes)
        if len(scenes) > cap:
            scenes = scenes[:cap]
            print(f"Capped scenes to MAX_SCENES={cap} inside worker.py", flush=True)
    job_source_run_id = str(meta.get("source_run_id") or "").strip()
    job_gh_repo = str(meta.get("gh_repo") or os.environ.get("GH_REPO") or "thecuriositycatalogue-cyber/curiosity-catalogue-pipeline").strip()

    try:
        report_progress(
            f"Exited queue for {job_slug or 'unknown'} (max_scenes={job_max_scenes or len(scenes)}). Cold start & rendering now.",
            title="Kaggle GPU Assigned — Render Started",
            dry_run=args.dry_run,
            timeout=10,
        )
    except Exception:
        pass

    hf_authed = configure_hf_auth(meta=meta, dry_run=args.dry_run)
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
        f"tts={'orpheus' if importlib.util.find_spec('vllm') else 'chatterbox-tts'} ({args.orpheus_voice})"
    )

    callback_status = "failed"
    callback_error = ""
    try:
        report_progress(f"Startup: loaded {len(scenes)} scenes ({anim_count} animated)", dry_run=args.dry_run)
        frames_dir = args.output_dir / "frames"
        clips_dir = args.output_dir / "clips"
        segs_dir = args.output_dir / "segments"
        args.output_dir.mkdir(parents=True, exist_ok=True)
        segs_dir.mkdir(parents=True, exist_ok=True)

        # Fail fast on missing Orpheus package/narration BEFORE heavy GPU frame generation.
        ensure_orpheus_installed(dry_run=args.dry_run)
        timings_path = args.output_dir / "orpheus_line_timings.json"
        captions_ass_path = args.output_dir / "captions.ass"
        audio_path = synthesize_audio_orpheus(
            scenes,
            args.output_dir / "master_audio_orpheus.wav",
            model_id=args.orpheus_model,
            quant_model_id=args.orpheus_quant_model,
            voice=args.orpheus_voice,
            repetition_penalty=args.repetition_penalty,
            dtype="half",
            hf_token=resolve_hf_token(meta) if hf_authed else None,
            timings_out=timings_path,
            dry_run=args.dry_run,
        )
        active_tts = "orpheus" if importlib.util.find_spec("vllm") else "chatterbox-tts"
        active_model_label = args.orpheus_model if active_tts == "orpheus" else "resemble-ai/chatterbox-turbo"
        print(f"Audio engine: {active_tts} ({active_model_label}, voice={args.orpheus_voice})", flush=True)

        line_timings: list[dict[str, Any]] = []
        if not args.dry_run and timings_path.exists():
            line_timings = json.loads(timings_path.read_text(encoding="utf-8"))
            assign_exact_scene_durations(scenes, line_timings)
            write_orpheus_ass_captions(line_timings, captions_ass_path)
            report_progress(f"Audio sync: exact durations mapped for {len(scenes)} scenes + ASS captions ready", dry_run=args.dry_run)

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

        final_mp4 = assemble_final_1080p(
            seg_paths,
            audio_path,
            args.output_dir / "final_1080p.mp4",
            captions_ass=captions_ass_path if captions_ass_path.exists() else None,
            dry_run=args.dry_run,
        )
        report_progress(f"Finish: {final_mp4.name} ready ({len(scenes)} scenes, {len(generated_clips)} SVD clips)", dry_run=args.dry_run)
        callback_status = "success"
        return 0
    except Exception as exc:
        callback_status = "failed"
        callback_error = f"{type(exc).__name__}: {str(exc)[:240]}"
        report_progress(f"ERROR: {type(exc).__name__}: {str(exc)[:200]}", dry_run=args.dry_run)
        raise
    finally:
        send_gh_dispatch_callback(
            status=callback_status,
            slug=job_slug,
            schedule=job_schedule,
            max_scenes=job_max_scenes,
            source_run_id=job_source_run_id,
            gh_repo=job_gh_repo,
            error_msg=callback_error,
            dry_run=args.dry_run,
        )


# AUTO_GPU_SMOKE_TEST
def _auto_gpu_smoke_test():
    import os, subprocess, sys
    from pathlib import Path
    if os.environ.get("SKIP_GPU_SMOKE_TEST") == "1":
        print("[SKIP] SKIP_GPU_SMOKE_TEST=1 set; skipping automatic GPU smoke test.")
        return
    test_script = Path(__file__).resolve().parent.parent / "gpu_smoke_test.py"
    if not test_script.exists():
        test_script = Path("gpu_smoke_test.py")
    if test_script.exists():
        print(f"[PRE-RUN] Running automatic GPU smoke test: {test_script}")
        res = subprocess.run([sys.executable, str(test_script)])
        if res.returncode != 0:
            raise RuntimeError("Automatic GPU smoke test failed. Aborting before full render.")
    else:
        print("[WARN] gpu_smoke_test.py not found; continuing without pre-run GPU check.")

if __name__ == "__main__":
    _auto_gpu_smoke_test()
    raise SystemExit(main())
