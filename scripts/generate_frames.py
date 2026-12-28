#!/usr/bin/env python3
"""Generate 16:9 stickman body illustration PNGs via Pollinations.ai.

Reads projects/<slug>/scenes_prompts.json (or auto-generates it from beats.json
when missing), prepends the locked visual-bible prefix, and downloads 16:9 PNGs
with retry/backoff to projects/<slug>/frames/scene_XX.png without overwriting
any existing frame (so Colab-generated PNGs are always preserved).
"""

from __future__ import annotations

import argparse
import base64
import hashlib
from io import BytesIO
import json
import os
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
POLLINATIONS_CLASSIC_URL = "https://image.pollinations.ai/prompt/"
POLLINATIONS_BASE_URL = POLLINATIONS_CLASSIC_URL  # backward-compatible alias
POLLINATIONS_AUTH_URL = "https://gen.pollinations.ai/image/"
CLOUDFLARE_AI_URL_TEMPLATE = (
    "https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/@cf/black-forest-labs/flux-1-schnell"
)

DEFAULT_SEED = 42
DEFAULT_WIDTH = 1024
DEFAULT_HEIGHT = 576
DEFAULT_MODEL = "flux"
DEFAULT_MAX_RETRIES = 5
DEFAULT_TIMEOUT_SEC = 25.0
DEFAULT_BASE_BACKOFF_SEC = 10.0
DEFAULT_REQUEST_DELAY_SEC = 5.0
STRICT_MAX_FAILURE_RATIO = 0.20

def _load_render_spec() -> dict[str, Any]:
    spec_path = BASE_DIR / "config" / "render_spec.json"
    if spec_path.exists():
        try:
            return json.loads(spec_path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


_RENDER_SPEC = _load_render_spec()
_STYLE_SPEC = _RENDER_SPEC.get("style") or {}

STYLE_REF_PATH = str(_STYLE_SPEC.get("style_ref_path") or "assets/style_ref.png")
IP_ADAPTER_SCALE = float(_STYLE_SPEC.get("ip_adapter_scale") or 0.85)
VISUAL_BIBLE_BASE = str(_STYLE_SPEC.get("positive_prefix") or "")
VISUAL_BIBLE_LIGHT_BG = "flat solid-color room background"
VISUAL_BIBLE_DARK_BG = VISUAL_BIBLE_LIGHT_BG
VISUAL_BIBLE_SUFFIX = str(
    _STYLE_SPEC.get("positive_suffix")
    or "simple 2D flat cartoon illustration in Ink Explainer style, clean bold black outlines, flat solid-color room background, single unobstructed wide shot, clean unobstructed corners with no logos or watermarks, 16:9"
)
NEGATIVE_PROMPT = str(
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
_FORBIDDEN_TRIGGERS_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(t) for t in sorted(FORBIDDEN_TRIGGERS, key=len, reverse=True)) + r")\b",
    flags=re.IGNORECASE,
)
TARGET_ASPECT_RATIO = 16.0 / 9.0
MAX_ASPECT_DEVIATION = 0.25

RETRIABLE_HTTP_CODES = {408, 425, 429, 500, 502, 503, 504}


_NO_TEXT_STRIP_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bvisual\s+concept\s*:\s*[^,.;]+", flags=re.IGNORECASE), ""),
    (re.compile(r"\b(?:label|caption|headline|subtitle|title\s+text|banner\s+text|sign\s+reading|banner\s+saying)\s*:\s*[^,.;]+", flags=re.IGNORECASE), ""),
    (_FORBIDDEN_TRIGGERS_RE, ""),
    (re.compile(r"\b(?:with\s+)?(?:a\s+|an\s+)?(?:flat\s+)?(?:solid\s+)?(?:crisp\s+)?(?:plain\s+)?(?:pure\s+)?(?:blank\s+)?(?:empty\s+)?(?:stark\s+)?white\s+(?:void|background|backdrop)\b", flags=re.IGNORECASE), "clean flat solid-color full-frame background"),
    (re.compile(r"\b(?:cozy\s+|solid\s+|flat\s+)?(?:dark\s+blue|moody\s+navy|midnight[- ]navy|flat\s+navy|#152238)\s*(?:background|backdrop)?\b", flags=re.IGNORECASE), "soft warm pastel teal"),
    (re.compile(r"#[0-9A-Fa-f]{6}\b"), ""),
    (re.compile(r"\b(?:zero|no)\s+(?:text|words|letters|numbers|labels|captions|gradients|shadows|gibberish|clutter)\b", flags=re.IGNORECASE), ""),
    (re.compile(r'["\u201c\u201d][^"\u201c\u201d]{1,80}["\u201c\u201d]'), ""),
)


def sanitize_scene_prompt_no_text(scene_prompt: str) -> str:
    """Strip text/label/speech-bubble requests and dark-blue background hints from AI scene prompts."""
    cleaned = scene_prompt.strip()
    for pat, repl in _NO_TEXT_STRIP_PATTERNS:
        cleaned = pat.sub(repl, cleaned)
    cleaned = re.sub(r"\s*,\s*,+", ", ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    cleaned = cleaned.strip(" ,.;:")
    return cleaned


def build_visual_prompt(scene_prompt: str, bg_mode: str = "light") -> str:
    """Prepend the locked bright Ink Explainer visual-bible prefix and strict zero-text suffix.

    Always locks to the cohesive bright off-white / soft light-pastel palette
    (ignoring dark bg_mode flags so frames never jump to dark blue).
    """
    _ = bg_mode  # Cohesive palette lock: dark-blue backgrounds disabled pipeline-wide.
    cleaned = scene_prompt.strip()
    if VISUAL_BIBLE_BASE and cleaned.lower().startswith(VISUAL_BIBLE_BASE.lower()):
        cleaned = cleaned[len(VISUAL_BIBLE_BASE):].strip(" ,")
    cleaned = sanitize_scene_prompt_no_text(cleaned)
    parts: list[str] = []
    if VISUAL_BIBLE_BASE:
        parts.append(VISUAL_BIBLE_BASE)
    if cleaned:
        parts.append(cleaned)
    if VISUAL_BIBLE_SUFFIX:
        parts.append(VISUAL_BIBLE_SUFFIX)
    return ", ".join(parts)


def resolve_image_provider(requested: str = "auto") -> dict[str, Any]:
    """Select active image provider from CLI flag and env secrets.

    Priority in 'auto' mode:
      1. cloudflare (CLOUDFLARE_ACCOUNT_ID + CLOUDFLARE_API_TOKEN) -> ~200+ free FLUX images/day
      2. pollinations authenticated (POLLINATIONS_API_KEY) -> gen.pollinations.ai with Bearer token
      3. pollinations classic (no key) -> image.pollinations.ai (heavily throttled / may return 402/503)
    """
    choice = requested.strip().lower()
    cf_account = os.environ.get("CLOUDFLARE_ACCOUNT_ID", "").strip()
    cf_token = os.environ.get("CLOUDFLARE_API_TOKEN", "").strip()
    poll_key = os.environ.get("POLLINATIONS_API_KEY", "").strip()

    if choice == "cloudflare":
        if not cf_account or not cf_token:
            raise RuntimeError(
                "Provider 'cloudflare' requires CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN env vars."
            )
        return {"name": "cloudflare", "account_id": cf_account, "api_key": cf_token, "authenticated": True}

    if choice == "pollinations":
        return {"name": "pollinations", "api_key": poll_key or None, "authenticated": bool(poll_key)}

    if cf_account and cf_token:
        return {"name": "cloudflare", "account_id": cf_account, "api_key": cf_token, "authenticated": True}
    if poll_key:
        return {"name": "pollinations", "api_key": poll_key, "authenticated": True}
    return {"name": "pollinations", "api_key": None, "authenticated": False}


def build_pollinations_url(
    full_prompt: str,
    *,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    seed: int = DEFAULT_SEED,
    model: str = DEFAULT_MODEL,
    authenticated: bool = False,
) -> str:
    """Construct a Pollinations.ai URL (gen.pollinations.ai when authenticated, else classic)."""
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
    base_url = POLLINATIONS_AUTH_URL if authenticated else POLLINATIONS_CLASSIC_URL
    return f"{base_url}{encoded_prompt}?{query}"


def build_image_request(
    full_prompt: str,
    *,
    provider: dict[str, Any],
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    seed: int = DEFAULT_SEED,
    model: str = DEFAULT_MODEL,
) -> tuple[urllib_request.Request, str]:
    """Build a urllib Request for the chosen provider and return (request, redacted_url)."""
    headers: dict[str, str] = {"User-Agent": "TheCuriosityCatalogue/1.0 (stickman-explainer-pipeline)"}
    if provider["name"] == "cloudflare":
        url = CLOUDFLARE_AI_URL_TEMPLATE.format(account_id=provider["account_id"])
        headers["Authorization"] = f"Bearer {provider['api_key']}"
        headers["Content-Type"] = "application/json"
        # @cf/black-forest-labs/flux-1-schnell only accepts prompt and steps (max 8);
        # width/height are not supported and outputs default to 1024x1024 (cropped to 16:9 on save).
        body = json.dumps(
            {
                "prompt": full_prompt,
                "steps": 4,
            }
        ).encode("utf-8")
        return urllib_request.Request(url, data=body, headers=headers, method="POST"), url

    is_auth = bool(provider.get("api_key"))
    url = build_pollinations_url(
        full_prompt,
        width=width,
        height=height,
        seed=seed,
        model=model,
        authenticated=is_auth,
    )
    if is_auth:
        headers["Authorization"] = f"Bearer {provider['api_key']}"
    return urllib_request.Request(url, headers=headers), url


def _extract_image_bytes(raw_bytes: bytes, provider_name: str) -> bytes:
    """Decode raw PNG bytes or Cloudflare JSON {result: {image: base64}} payloads."""
    if provider_name == "cloudflare" and raw_bytes.lstrip().startswith(b"{"):
        parsed = json.loads(raw_bytes.decode("utf-8"))
        if not parsed.get("success", True):
            raise ValueError(f"Cloudflare Workers AI error: {parsed.get('errors') or parsed}")
        b64_img = (parsed.get("result") or {}).get("image")
        if not b64_img:
            raise ValueError(f"Cloudflare response missing result.image: {str(parsed)[:200]}")
        return base64.b64decode(b64_img)
    return raw_bytes


def _infer_bg_mode(beat: dict[str, Any]) -> str:
    """Always use cohesive bright Ink Explainer palette (no dark-blue switching)."""
    _ = beat
    return "light"


def _describe_beat_scene(beat: dict[str, Any]) -> str:
    action = str(beat.get("action") or beat.get("pose") or "explaining").replace("_", " ")
    prop = str(beat.get("prop_type") or "").replace("_", " ").strip()
    text = re.sub(r"\s+", " ", str(beat.get("text") or "")).strip()
    snippet = text[:140].rstrip(" ,.;:")

    bits = [f"expressive stickman {action}"]
    if prop:
        bits.append(f"simple flat prop: {prop}")
    if snippet:
        bits.append(f"scene depicting: {snippet}")
    return sanitize_scene_prompt_no_text(", ".join(bits))


def format_scene_filename(scene_id: int) -> str:
    """Return scene_XX.png (zero-padded to at least 2 digits)."""
    return f"scene_{scene_id:02d}.png"


MAX_ANIMATED_HARD_CAP = 15
DEFAULT_ESTIMATED_WPM = 150.0
ANIMATED_ACTION_PRIORITY: dict[str, int] = {
    "walking_in": 3,
    "walking": 3,
    "frantic_typing": 3,
    "shocked_recoil": 3,
    "shocked_lean": 3,
    "pointing_chart": 2,
    "thinking_scratch": 2,
    "talking_explain": 2,
    "talking_gesture": 2,
    "slumped_exhausted": 1,
    "slumped_tired": 1,
}
PHYSICAL_MOTION_PATTERN = re.compile(
    r"\b(walk\w*|run\w*|typ\w*|jump\w*|point\w*|reach\w*|grab\w*|turn\w*|wav\w*|"
    r"fall\w*|rac\w*|chas\w*|recoil\w*|nod\w*|slam\w*|sprint\w*|step\w*|scratch\w*|"
    r"gestur\w*|throw\w*|push\w*|pull\w*|open\w*|clos\w*|stand\w*|leap\w*|rush\w*|"
    r"shrug\w*|pac\w*|run\w*|moving|interact\w*)\b",
    flags=re.IGNORECASE,
)


def compute_max_animated(estimated_duration_minutes: float) -> int:
    """Compute allowed animated-scene budget: ~1 per minute, clamped to [1, 15]."""
    return min(MAX_ANIMATED_HARD_CAP, max(1, int(estimated_duration_minutes)))


def estimate_duration_minutes(
    beats: list[dict[str, Any]] | None = None,
    *,
    total_words: int | None = None,
    wpm: float = DEFAULT_ESTIMATED_WPM,
) -> float:
    """Estimate script duration in minutes from explicit word count, beat durations, or beat text."""
    if total_words is not None and total_words > 0:
        return total_words / max(1.0, float(wpm))
    if not beats:
        return 1.0
    durations = [float(b["duration_sec"]) for b in beats if b.get("duration_sec") is not None]
    if len(durations) == len(beats) and sum(durations) > 0:
        return sum(durations) / 60.0
    seen_sids: set[Any] = set()
    words = 0
    for idx, b in enumerate(beats):
        sid = b.get("sentence_id", idx)
        if sid in seen_sids:
            continue
        seen_sids.add(sid)
        words += len(str(b.get("text") or "").split())
    if words > 0:
        return words / max(1.0, float(wpm))
    return (len(beats) * 3.0) / 60.0


def _animate_priority_score(scene: dict[str, Any], beat: dict[str, Any] | None = None) -> int:
    """Score how strongly a scene depicts physical movement, gesture, or interaction."""
    action = str((beat or {}).get("action") or scene.get("action") or "").strip().lower()
    score = ANIMATED_ACTION_PRIORITY.get(action, 0)
    prompt_text = str(scene.get("prompt") or "")
    motion_hits = len(PHYSICAL_MOTION_PATTERN.findall(prompt_text))
    return score * 2 + min(motion_hits, 4)


def _select_evenly_spaced_indices(
    candidate_indices: list[int],
    scores: dict[int, int],
    *,
    total_scenes: int,
    max_animated: int,
) -> set[int]:
    """Select up to max_animated candidate indices spread evenly across the video, preferring higher action."""
    if len(candidate_indices) <= max_animated:
        return set(candidate_indices)
    if max_animated <= 0 or total_scenes <= 0:
        return set()

    selected: list[int] = []
    used: set[int] = set()
    bucket_size = total_scenes / float(max_animated)

    # Pass 1: pick the highest-action candidate closest to each equal-width slot center.
    for slot in range(max_animated):
        slot_start = slot * bucket_size
        slot_end = (slot + 1) * bucket_size
        slot_center = (slot_start + slot_end) * 0.5
        in_slot = [i for i in candidate_indices if i not in used and slot_start <= i < slot_end]
        if not in_slot:
            continue
        best = max(in_slot, key=lambda i: (scores.get(i, 0), -abs(i - slot_center)))
        selected.append(best)
        used.add(best)

    # Pass 2: if some slots had no candidates, fill remaining budget with highest-action candidates
    # farthest from already-selected indices.
    remaining = [i for i in candidate_indices if i not in used]
    while len(selected) < max_animated and remaining:
        def _rank(idx: int) -> tuple[float, int]:
            min_dist = min((abs(idx - s) for s in selected), default=float(total_scenes))
            return (min_dist, scores.get(idx, 0))

        best = max(remaining, key=_rank)
        selected.append(best)
        used.add(best)
        remaining.remove(best)

    return set(selected)


def enforce_animate_budget(
    scenes: list[dict[str, Any]],
    *,
    estimated_duration_minutes: float,
    beats: list[dict[str, Any]] | None = None,
    auto_select_when_missing: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Validate and enforce the dynamic animate cap across a list of scene dicts.

    Guarantees every scene contains a boolean `"animate"` field. If more than
    `max_animated = min(15, max(1, int(estimated_duration_minutes)))` scenes are
    marked True, keeps the most evenly spaced / highest-action scenes and flips the
    rest to False.
    """
    max_animated = compute_max_animated(estimated_duration_minutes)
    beat_by_id: dict[int, dict[str, Any]] = {}
    for b in beats or []:
        try:
            beat_by_id[int(b["beat_id"])] = b
        except (KeyError, TypeError, ValueError):
            continue

    scores: dict[int, int] = {}
    for idx, sc in enumerate(scenes):
        bid = sc.get("beat_id")
        beat = beat_by_id.get(int(bid)) if bid is not None else None
        scores[idx] = _animate_priority_score(sc, beat)

    has_explicit_flags = any("animate" in sc for sc in scenes)
    if auto_select_when_missing and not has_explicit_flags:
        eligible = [idx for idx, sc in enumerate(scenes) if scores[idx] >= 3]
        keep = _select_evenly_spaced_indices(
            eligible,
            scores,
            total_scenes=len(scenes),
            max_animated=max_animated,
        )
        for idx, sc in enumerate(scenes):
            sc["animate"] = idx in keep
        marked_before = len(eligible)
        flipped_to_false = max(0, marked_before - len(keep))
    else:
        marked = [idx for idx, sc in enumerate(scenes) if bool(sc.get("animate", False))]
        marked_before = len(marked)
        if marked_before > max_animated:
            keep = _select_evenly_spaced_indices(
                marked,
                scores,
                total_scenes=len(scenes),
                max_animated=max_animated,
            )
            for idx, sc in enumerate(scenes):
                sc["animate"] = idx in keep
            flipped_to_false = marked_before - len(keep)
        else:
            keep = set(marked)
            for idx, sc in enumerate(scenes):
                sc["animate"] = bool(sc.get("animate", False))
            flipped_to_false = 0

    report = {
        "estimated_duration_minutes": round(float(estimated_duration_minutes), 2),
        "max_animated": max_animated,
        "total_scenes": len(scenes),
        "marked_before": marked_before,
        "animated_count": len(keep),
        "flipped_to_false": flipped_to_false,
    }
    return scenes, report


def generate_prompts_from_beats(
    beats: list[dict[str, Any]],
    seed: int = DEFAULT_SEED,
    *,
    estimated_duration_minutes: float | None = None,
) -> dict[str, Any]:
    """Generate a reproducible scenes_prompts.json payload from project beats with dynamic animate budget."""
    est_min = (
        float(estimated_duration_minutes)
        if estimated_duration_minutes is not None
        else estimate_duration_minutes(beats)
    )
    scenes: list[dict[str, Any]] = []
    for idx, beat in enumerate(beats, start=1):
        beat_id = int(beat.get("beat_id") or idx)
        bg_mode = _infer_bg_mode(beat)
        raw_prompt = _describe_beat_scene(beat)
        scene_entry: dict[str, Any] = {
            "scene_id": beat_id,
            "beat_id": beat_id,
            "filename": format_scene_filename(beat_id),
            "bg": bg_mode,
            "prompt": raw_prompt,
        }
        if "animate" in beat:
            scene_entry["animate"] = bool(beat["animate"])
        scenes.append(scene_entry)

    scenes, anim_report = enforce_animate_budget(
        scenes,
        estimated_duration_minutes=est_min,
        beats=beats,
        auto_select_when_missing=True,
    )
    return {
        "style_lock": VISUAL_BIBLE_BASE,
        "light_background": VISUAL_BIBLE_LIGHT_BG,
        "dark_background": VISUAL_BIBLE_DARK_BG,
        "seed": seed,
        "estimated_duration_minutes": anim_report["estimated_duration_minutes"],
        "max_animated": anim_report["max_animated"],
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
                    "animate": False,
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
                "animate": bool(item.get("animate", False)),
            }
            if isinstance(item.get("beat_ids"), list):
                entry["beat_ids"] = [int(b) for b in item["beat_ids"]]
            entries.append(entry)
    return entries, file_seed


def _enrich_acting_inplace(scenes: list[dict[str, Any]]) -> bool:
    """Attach full-body acting metadata (v2 anti-head-bob) in-place; never fatal.

    Returns True when any scene's acting block changed (caller persists it so
    scripts/qa_gate.py can enforce the anti-head-bob check on the GH Actions
    path, matching the Kaggle ai_scene_composer path).
    """

    def _snapshot() -> list[str]:
        return [json.dumps(sc.get("acting") or {}, sort_keys=True, default=str) for sc in scenes if isinstance(sc, dict)]

    before = _snapshot()
    try:
        if str(SCRIPT_DIR) not in sys.path:
            sys.path.insert(0, str(SCRIPT_DIR))
        from action_director import enrich_scenes_with_acting  # noqa: PLC0415

        enrich_scenes_with_acting(scenes)
    except Exception as exc:  # noqa: BLE001
        print(f"Warning: acting enrichment skipped ({exc})", flush=True)
        return False
    return _snapshot() != before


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
        if _enrich_acting_inplace(entries):
            try:
                if isinstance(raw, dict):
                    raw["scenes"] = entries
                    prompts_path.write_text(json.dumps(raw, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                elif isinstance(raw, list):
                    prompts_path.write_text(json.dumps(entries, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            except Exception as exc:  # noqa: BLE001
                print(f"Warning: could not persist acting enrichment to {prompts_path.name} ({exc})", flush=True)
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
    _enrich_acting_inplace(payload["scenes"])
    if write_missing:
        prompts_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"Generated {len(payload['scenes'])} scene prompts from {source_path.name} -> {prompts_path}", flush=True)
    return payload["scenes"], seed, prompts_path


def derive_project_seed(project_dir: Path) -> int:
    """Return a deterministic fixed seed derived from the project slug."""
    digest = hashlib.sha256(project_dir.name.encode("utf-8")).hexdigest()[:8]
    return max(1, int(digest, 16) % 2_147_483_647)


def _decode_and_save_png(
    image_bytes: bytes,
    dest_path: Path,
    width: int,
    height: int,
    *,
    allow_center_crop: bool = False,
) -> None:
    """Verify bytes are a non-corrupt 16:9 image, save atomically as PNG, and validate output."""
    with Image.open(BytesIO(image_bytes)) as probe:
        probe.verify()

    tmp_path = dest_path.with_suffix(".tmp.png")
    try:
        with Image.open(BytesIO(image_bytes)) as img:
            src_w, src_h = img.size
            if src_w < 64 or src_h < 64:
                raise ValueError(f"Image dimensions too small: {src_w}x{src_h}")
            rgb = img.convert("RGB")
            aspect = src_w / float(src_h)
            if abs(aspect - TARGET_ASPECT_RATIO) > MAX_ASPECT_DEVIATION:
                if not allow_center_crop:
                    raise ValueError(
                        f"Image aspect ratio {aspect:.2f} ({src_w}x{src_h}) is not 16:9"
                    )
                if aspect < TARGET_ASPECT_RATIO:
                    crop_h = max(1, round(src_w / TARGET_ASPECT_RATIO))
                    top = (src_h - crop_h) // 2
                    rgb = rgb.crop((0, top, src_w, top + crop_h))
                else:
                    crop_w = max(1, round(src_h * TARGET_ASPECT_RATIO))
                    left = (src_w - crop_w) // 2
                    rgb = rgb.crop((left, 0, left + crop_w, src_h))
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


class FatalImageProviderError(RuntimeError):
    """Raised on non-recoverable auth/billing/quota errors (e.g. HTTP 401/402 or CF 4006) in strict mode."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def _is_cloudflare_quota_4006(err_body: str) -> bool:
    """Return True if an HTTP 429 error body indicates Cloudflare error code 4006 (daily neuron quota)."""
    if not err_body:
        return False
    try:
        payload = json.loads(err_body)
    except (json.JSONDecodeError, TypeError, ValueError):
        payload = None
    if isinstance(payload, dict):
        errors = payload.get("errors")
        if isinstance(errors, list):
            for entry in errors:
                if not isinstance(entry, dict):
                    continue
                if str(entry.get("code")) == "4006":
                    return True
                if "10,000 neurons" in str(entry.get("message", "")).lower():
                    return True
    return bool(
        re.search(r'"code"\s*:\s*4006\b', err_body)
        or "daily free allocation of 10,000 neurons" in err_body.lower()
    )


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
    request_obj: urllib_request.Request | None = None,
    provider_name: str = "pollinations",
) -> dict[str, Any]:
    """Download an AI illustration frame with exponential backoff and atomic PNG save."""
    fetch = opener or urllib_request.urlopen
    last_err: Exception | None = None
    last_status: int | None = None
    fatal_4006_msg: str | None = None

    for attempt in range(1, max_retries + 1):
        req = request_obj or urllib_request.Request(
            url,
            headers={"User-Agent": "TheCuriosityCatalogue/1.0 (stickman-explainer-pipeline)"},
        )
        try:
            with fetch(req, timeout=timeout_sec) as resp:
                status = int(getattr(resp, "status", 200))
                raw_data = resp.read()
            if status in {401, 402}:
                raise urllib_error.HTTPError(url, status, f"HTTP {status}", {}, None)
            if status in RETRIABLE_HTTP_CODES:
                raise urllib_error.HTTPError(url, status, f"HTTP {status}", {}, None)
            data = _extract_image_bytes(raw_data, provider_name)
            if not data or len(data) < 256:
                raise ValueError(f"Downloaded payload too small ({len(data)} bytes)")
            _decode_and_save_png(
                data,
                dest_path,
                width=width,
                height=height,
                allow_center_crop=(provider_name == "cloudflare"),
            )
            return {
                "status": "downloaded",
                "path": str(dest_path),
                "bytes": dest_path.stat().st_size,
                "attempts": attempt,
            }
        except urllib_error.HTTPError as err:
            last_err = err
            last_status = err.code
            err_body = ""
            try:
                raw_err = err.read()
                if raw_err:
                    err_body = raw_err.decode("utf-8", errors="replace").strip()
            except Exception:
                err_body = ""
            retry_after = ""
            if getattr(err, "headers", None):
                retry_after = str(err.headers.get("Retry-After") or "").strip()
            print(
                f"HTTP {err.code} on {dest_path.name} (attempt {attempt}/{max_retries})"
                + (f" Retry-After={retry_after}" if retry_after else "")
                + (f" body={err_body}" if err_body else ""),
                file=sys.stderr,
                flush=True,
            )
            if err.code == 429 and _is_cloudflare_quota_4006(err_body):
                fatal_4006_msg = (
                    f"Cloudflare error 4006 (daily free allocation of 10,000 neurons exhausted) "
                    f"on {dest_path.name}: {err_body}"
                )
                break
            if err.code in {401, 402} or err.code not in RETRIABLE_HTTP_CODES or attempt >= max_retries:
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

    if fatal_4006_msg is not None:
        raise FatalImageProviderError(fatal_4006_msg, status_code=429)

    if last_status in {401, 402}:
        raise FatalImageProviderError(
            f"Provider '{provider_name}' returned HTTP {last_status} on {dest_path.name} ({last_err}). "
            "Set POLLINATIONS_API_KEY (from https://enter.pollinations.ai/keys) or "
            "CLOUDFLARE_ACCOUNT_ID + CLOUDFLARE_API_TOKEN (free ~200 FLUX images/day) in GitHub Secrets, "
            "",
            status_code=last_status,
        )
    raise RuntimeError(f"Failed to download {dest_path.name} after {max_retries} attempts: {last_err}")


def generate_frames_for_project(
    project_dir: Path,
    *,
    seed: int | None = None,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    model: str = DEFAULT_MODEL,
    provider_name: str = "auto",
    max_retries: int = DEFAULT_MAX_RETRIES,
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
    base_backoff_sec: float = DEFAULT_BASE_BACKOFF_SEC,
    delay_sec: float = DEFAULT_REQUEST_DELAY_SEC,
    max_scenes: int | None = None,
    single_frame: str | None = None,
    strict: bool = False,
    max_failure_ratio: float = STRICT_MAX_FAILURE_RATIO,
    dry_run: bool = False,
    fallback_on_error: bool = True,
    opener: Any = None,
    sleep_fn: Any = time.sleep,
) -> dict[str, Any]:
    """Generate missing 16:9 PNG frames for a project without overwriting existing files.

    In strict mode (used by cloud_render.yml when use_pollinations=true):
      - HTTP 401/402 fails fast immediately (never masks billing errors with copies).
      - Frame 0 failing aborts immediately with a non-zero exit.
      - Failure ratio > max_failure_ratio (default 20%) aborts before rendering/uploading.
    """
    provider = resolve_image_provider(provider_name)
    requested_seed = derive_project_seed(project_dir) if seed is None else seed
    entries, file_seed, prompts_path = load_or_create_scene_prompts(
        project_dir,
        seed=requested_seed,
        write_missing=not dry_run,
    )
    active_seed = seed if seed is not None else file_seed

    if single_frame:
        base_entry = entries[0]
        entries = [{**base_entry, "filename": single_frame}]
    elif max_scenes is not None and max_scenes >= 0:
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
        req_obj, redacted_url = build_image_request(
            full_prompt,
            provider=provider,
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
                    "provider": provider["name"],
                    "authenticated": provider["authenticated"],
                    "bg": entry.get("bg", "light"),
                    "prompt": full_prompt,
                    "url": redacted_url,
                }
            )
            continue

        try:
            res = download_frame_with_retry(
                redacted_url,
                dest_path,
                width=width,
                height=height,
                max_retries=max_retries,
                timeout_sec=timeout_sec,
                base_backoff_sec=base_backoff_sec,
                opener=opener,
                sleep_fn=sleep_fn,
                request_obj=req_obj,
                provider_name=provider["name"],
            )
            downloaded += 1
            last_valid_frame = dest_path
            results.append({"filename": filename, **res})
            print(f"Saved frame {filename} ({res['bytes']} bytes, attempts={res['attempts']})", flush=True)
        except FatalImageProviderError as err:
            if strict:
                raise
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
            else:
                fallback_svg += 1
                results.append({"filename": filename, "status": "fallback_svg", "error": str(err)})
            print(f"Warning: {err}", file=sys.stderr, flush=True)
        except RuntimeError as err:
            if strict and idx == 0 and last_valid_frame is None:
                raise RuntimeError(
                    f"HARD FAIL-SAFE: Frame 0 ({filename}) failed in strict mode ({err}). "
                    "Aborting workflow so a bad SVG-fallback video is not uploaded to YouTube."
                ) from err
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

    failed_count = reused_prev_frame + fallback_svg
    total_count = len(entries)
    failure_ratio = (failed_count / float(total_count)) if total_count > 0 else 0.0
    if strict and not dry_run and total_count > 0 and failure_ratio > max_failure_ratio:
        raise RuntimeError(
            f"HARD FAIL-SAFE: {failed_count}/{total_count} frames failed ({failure_ratio:.1%} > "
            f"{max_failure_ratio:.0%} limit). Aborting workflow before rendering/uploading."
        )

    summary = {
        "project_dir": str(project_dir),
        "prompts_file": str(prompts_path),
        "frames_dir": str(frames_dir),
        "provider": provider["name"],
        "authenticated": provider["authenticated"],
        "seed": active_seed,
        "width": width,
        "height": height,
        "model": model,
        "total": total_count,
        "downloaded": downloaded,
        "skipped": skipped,
        "planned": planned,
        "reused_prev_frame": reused_prev_frame,
        "fallback_svg": fallback_svg,
        "failure_ratio": round(failure_ratio, 4),
        "results": results,
    }
    print(
        f"Frames summary: provider={provider['name']} auth={provider['authenticated']} "
        f"total={total_count} downloaded={downloaded} skipped={skipped} "
        f"reused_prev_frame={reused_prev_frame} fallback_svg={fallback_svg} "
        f"failure_ratio={failure_ratio:.1%} planned={planned} seed={active_seed}",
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
    parser.add_argument("--width", type=int, default=DEFAULT_WIDTH, help="Frame width in pixels (default: 1024)")
    parser.add_argument("--height", type=int, default=DEFAULT_HEIGHT, help="Frame height in pixels (default: 576)")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Image model name (default: {DEFAULT_MODEL})")
    parser.add_argument("--provider", choices=["auto", "cloudflare", "pollinations"], default="auto", help="Image provider (default: auto)")
    parser.add_argument("--max-retries", type=int, default=DEFAULT_MAX_RETRIES)
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_SEC)
    parser.add_argument("--base-backoff", type=float, default=DEFAULT_BASE_BACKOFF_SEC)
    parser.add_argument("--delay", type=float, default=DEFAULT_REQUEST_DELAY_SEC, help="Pause between requests in seconds")
    parser.add_argument("--max-scenes", type=int, default=None, help="Optional cap on number of scenes to process")
    parser.add_argument("--single-frame", default=None, help="Generate only one test frame with this filename (e.g. scene_00.png)")
    parser.add_argument("--strict", action="store_true", help="Hard fail-safe: exit non-zero on HTTP 401/402, Frame 0 failure, or >20%% failures")
    parser.add_argument("--max-failure-ratio", type=float, default=STRICT_MAX_FAILURE_RATIO, help="Max allowed failed frame ratio in --strict mode (default: 0.20)")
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
        provider_name=args.provider,
        max_retries=args.max_retries,
        timeout_sec=args.timeout,
        base_backoff_sec=args.base_backoff,
        delay_sec=args.delay,
        max_scenes=args.max_scenes,
        single_frame=args.single_frame,
        strict=args.strict,
        max_failure_ratio=args.max_failure_ratio,
        dry_run=args.dry_run,
    )
    if args.dry_run:
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
