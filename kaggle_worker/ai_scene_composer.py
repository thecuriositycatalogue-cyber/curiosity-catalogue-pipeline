#!/usr/bin/env python3
"""AI SVG Scene Composer: generates a unique, beat-matched Ink Explainer environment,
interactive prop target, and FULL-BODY character scene acting choreography (NO static head-bobbing)
for EVERY beat of EVERY Short and Long-Form video.

Uses free GEMINI_API_KEY (zero GPU, $0 cost, 100% CPU). Every generated SVG fragment
is strictly sanitized and XML-validated; any failed beat falls back cleanly to the
built-in procedural SVG environment library in worker.py.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

_SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from action_director import infer_beat_acting, normalize_acting  # noqa: E402

GEMINI_MODELS: tuple[str, ...] = (
    "gemini-2.5-flash",
    "gemini-2.0-flash",
    "gemini-1.5-flash",
)

_FORBIDDEN_SVG_RE = re.compile(
    r"<\s*(?:script|foreignObject|iframe|object|embed|style|link|meta)\b[^>]*>.*?</\s*(?:script|foreignObject|iframe|object|embed|style|link|meta)\s*>"
    r"|<\s*(?:script|foreignObject|iframe|object|embed|style|link|meta)\b[^>]*/?>"
    r"|\bon[a-z]+\s*=\s*(?:\"[^\"]*\"|'[^']*'|[^\s>]+)"
    r"|(?:javascript:|https?://)",
    flags=re.IGNORECASE | re.DOTALL,
)

_ALLOWED_PROPS = {"phone", "cup", "remote", "mic", "toothbrush", "book", "lamp", "trophy", "paper", "none"}
_ALLOWED_MOTIONS = {"reach", "hold", "point", "tap", "scrub", "wave", "none"}
_ALLOWED_FACES = {"talking", "happy", "shock", "cringe", "awkward", "thinking", "worried", "angry", "neutral", "sleeping"}
_ALLOWED_CAMERAS = {"wide_zoom_in", "punch_closeup", "pan_right", "pan_left", "dolly_out", "shake_cringe", "flashback_zoom"}
_ALLOWED_PERSONAS = {"friend", "stranger", "boss", "partner", "scientist", "ancient", "compare"}


def sanitize_svg_fragment(raw_svg: str) -> str:
    """Strip unsafe tags/attributes and verify well-formed SVG XML."""
    s = str(raw_svg or "").strip()
    if not s:
        return ""
    s = re.sub(r"^```(?:svg|xml|html)?\s*|\s*```$", "", s, flags=re.IGNORECASE).strip()
    m = re.match(r"^\s*<svg\b[^>]*>(.*)</svg>\s*$", s, flags=re.IGNORECASE | re.DOTALL)
    if m:
        s = m.group(1).strip()
    if not s or "<" not in s:
        return ""
    s = _FORBIDDEN_SVG_RE.sub("", s)
    try:
        ET.fromstring(f'<svg xmlns="http://www.w3.org/2000/svg">{s}</svg>')
    except ET.ParseError:
        return ""
    if len(s) < 40:
        return ""
    return s


def _call_gemini_json(prompt: str, api_key: str, *, timeout: int = 45) -> Any | None:
    if not api_key:
        return None
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.45,
            "responseMimeType": "application/json",
        },
    }
    data = json.dumps(payload).encode("utf-8")
    for model in GEMINI_MODELS:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
        for attempt in range(2):
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                txt = (
                    ((body.get("candidates") or [{}])[0].get("content") or {})
                    .get("parts", [{}])[0]
                    .get("text", "")
                )
                txt = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt.strip(), flags=re.IGNORECASE)
                return json.loads(txt)
            except urllib.error.HTTPError as exc:
                if exc.code in (429, 500, 503) and attempt == 0:
                    time.sleep(2.5)
                    continue
                break
            except Exception:
                break
    return None


def _normalize_spec(raw: dict[str, Any], *, beat_text: str = "", beat_index: int = 0) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    bg_svg = sanitize_svg_fragment(str(raw.get("bg_svg") or ""))
    if not bg_svg:
        return None
    fg_svg = sanitize_svg_fragment(str(raw.get("fg_svg") or ""))

    def _clamp(val: Any, lo: float, hi: float, default: float) -> float:
        try:
            return max(lo, min(hi, float(val)))
        except Exception:
            return default

    char_x = round(_clamp(raw.get("char_x"), 170, 760, 290), 1)
    char_y = round(_clamp(raw.get("char_y"), 240, 345, 310), 1)
    char_scale = round(_clamp(raw.get("char_scale"), 1.05, 1.48, 1.32), 2)
    in_bed = bool(raw.get("in_bed", False))
    is_dark = bool(raw.get("is_dark", False))

    face = str(raw.get("face") or "talking").strip().lower()
    if face not in _ALLOWED_FACES:
        face = "talking"
    camera = str(raw.get("camera") or "wide_zoom_in").strip().lower()
    if camera not in _ALLOWED_CAMERAS:
        camera = "wide_zoom_in"

    interact_raw = raw.get("interact") if isinstance(raw.get("interact"), dict) else {}
    motion = str(interact_raw.get("motion") or "none").strip().lower()
    if motion not in _ALLOWED_MOTIONS:
        motion = "none"
    prop = str(interact_raw.get("prop") or "none").strip().lower()
    if prop not in _ALLOWED_PROPS:
        prop = "none"
    interact = {
        "x": round(_clamp(interact_raw.get("x"), 140, 840, char_x + 140), 1),
        "y": round(_clamp(interact_raw.get("y"), 100, 420, char_y - 35), 1),
        "motion": motion,
        "prop": prop,
    }

    co_raw = raw.get("co_char") if isinstance(raw.get("co_char"), dict) else None
    co_char = None
    if co_raw and str(co_raw.get("persona") or "").strip().lower() in _ALLOWED_PERSONAS:
        co_face = str(co_raw.get("face") or "neutral").strip().lower()
        co_char = {
            "x": round(_clamp(co_raw.get("x"), 180, 820, 690), 1),
            "y": round(_clamp(co_raw.get("y"), 245, 345, 312), 1),
            "persona": str(co_raw["persona"]).strip().lower(),
            "face": co_face if co_face in _ALLOWED_FACES else "neutral",
            "action": str(co_raw.get("action") or "explain_gesture").strip(),
        }

    fallback_acting = infer_beat_acting(
        beat_text,
        prop=prop,
        face=face,
        beat_index=beat_index,
        has_co_char=co_char is not None,
    )
    acting = normalize_acting(raw.get("acting"), fallback=fallback_acting)

    return {
        "bg_svg": bg_svg,
        "fg_svg": fg_svg,
        "char_x": char_x,
        "char_y": char_y,
        "char_scale": char_scale,
        "in_bed": in_bed,
        "is_dark": is_dark,
        "face": face,
        "camera": camera,
        "interact": interact,
        "co_char": co_char,
        "acting": acting,
    }


def _build_batch_prompt(batch: list[dict[str, Any]]) -> str:
    items = [
        {
            "beat_index": item["beat_index"],
            "narration": item["text"],
            "hint": item.get("prompt") or item.get("label") or "",
        }
        for item in batch
    ]
    return (
        "You are the Lead 2D Art Director & Character Animator for 'The Curiosity Catalogue' (Ink Explainer YouTube style).\n"
        "For EACH narration beat below, design a UNIQUE, literal, story-accurate flat-2D SVG environment "
        "(viewBox 0 0 960 540) AND direct FULL-BODY CHARACTER ACTING (stance, locomotion, torso lean, both arms, gaze, lip_sync).\n"
        "CRITICAL ACTING RULE: Characters MUST physically act out every scene — NEVER static head-bobbing!\n"
        "Match posture, weight shift, locomotion, and hand-to-prop gestures to the exact narration beat.\n\n"
        "SVG RULES (STRICT):\n"
        "- Return ONLY inner SVG primitives (<rect>, <circle>, <ellipse>, <line>, <path>, <polygon>, <text>, <g>) — NO <svg> wrapper, NO <script>, NO external URLs, NO event handlers.\n"
        "- Always start bg_svg with a full-bleed background <rect width=\"960\" height=\"540\" fill=\"...\"/> and a ground/floor or desk/counter line.\n"
        "- Use bold Ink Explainer outlines: stroke=\"#141414\" stroke-width=\"3\" (or bright accent strokes on dark backgrounds), clean flat solid colors.\n"
        "- Keep key visual props inside x=220..760, y=90..410 so BOTH 16:9 Long-Form AND centered 9:16 Shorts frame them cleanly.\n"
        "- Do NOT draw the main hero character inside bg_svg/fg_svg — the engine animates the full-body hero at (char_x, char_y) using your `acting` + `interact` fields.\n\n"
        "Return strict JSON array (same length and beat_index order):\n"
        "[\n"
        "  {\n"
        "    \"beat_index\": 0,\n"
        "    \"is_dark\": false,\n"
        "    \"char_x\": 310,\n"
        "    \"char_y\": 312,\n"
        "    \"char_scale\": 1.32,\n"
        "    \"in_bed\": false,\n"
        "    \"face\": \"talking|happy|shock|cringe|awkward|thinking|worried|angry|neutral|sleeping\",\n"
        "    \"camera\": \"wide_zoom_in|punch_closeup|pan_right|pan_left|dolly_out|shake_cringe|flashback_zoom\",\n"
        "    \"interact\": {\"x\": 520, \"y\": 240, \"motion\": \"reach|hold|point|tap|scrub|wave|none\", \"prop\": \"phone|cup|remote|mic|toothbrush|book|lamp|trophy|paper|none\"},\n"
        "    \"acting\": {\n"
        "      \"stance\": \"standing|walking|leaning_forward|sitting|crouching|recoiling|celebrating|slumped\",\n"
        "      \"locomotion\": \"none|walk_in_left|walk_in_right|step_back|pace|lean_toward_prop\",\n"
        "      \"torso_lean_deg\": 8,\n"
        "      \"arm_left\": \"rest|point_prop|hold_prop|reach_prop|head_scratch|facepalm|shrug|cross_arms|gesture_explain|wave\",\n"
        "      \"arm_right\": \"rest|point_prop|hold_prop|reach_prop|head_scratch|facepalm|shrug|cross_arms|gesture_explain|wave\",\n"
        "      \"gaze_target\": \"camera|prop|co_char|up_think|down_cringe\",\n"
        "      \"lip_sync\": true\n"
        "    },\n"
        "    \"co_char\": null,\n"
        "    \"bg_svg\": \"<rect width='960' height='540' fill='#f6f1e7'/>...\",\n"
        "    \"fg_svg\": \"\"\n"
        "  }\n"
        "]\n\n"
        f"BEATS:\n{json.dumps(items, ensure_ascii=False)}"
    )


def compose_custom_scenes(
    plan: list[dict[str, Any]],
    *,
    api_key: str | None = None,
    batch_size: int = 6,
) -> int:
    """Enrich `plan` items in-place with AI-composed custom_scene + full-body acting specs."""
    key = (api_key if api_key is not None else os.environ.get("GEMINI_API_KEY", "")).strip()
    if not plan:
        return 0

    enriched = 0
    indexed = [
        {
            "beat_index": i,
            "text": str(p.get("text") or p.get("narration_text") or "").strip(),
            "prompt": str(p.get("prompt") or "").strip(),
            "label": str(p.get("label") or "").strip(),
        }
        for i, p in enumerate(plan)
        if not p.get("custom_scene")
    ]
    if not indexed:
        return 0

    if key:
        for start in range(0, len(indexed), batch_size):
            batch = indexed[start : start + batch_size]
            prompt = _build_batch_prompt(batch)
            res = _call_gemini_json(prompt, key)
            if not isinstance(res, list):
                continue
            by_idx = {int(item["beat_index"]): item for item in res if isinstance(item, dict) and "beat_index" in item}
            for b in batch:
                idx = b["beat_index"]
                spec = _normalize_spec(by_idx.get(idx, {}), beat_text=b["text"], beat_index=idx)
                if spec:
                    plan[idx]["custom_scene"] = spec
                    plan[idx]["env"] = "custom_scene"
                    plan[idx]["face"] = spec["face"]
                    plan[idx]["camera"] = spec["camera"]
                    plan[idx]["acting"] = spec["acting"]
                    if spec["interact"]["motion"] != "none":
                        plan[idx]["action"] = "interact"
                    enriched += 1

    # Guarantee every beat has full-body acting choreography even if Gemini skipped a beat
    for idx, p in enumerate(plan):
        if not isinstance(p.get("acting"), dict):
            p["acting"] = infer_beat_acting(
                str(p.get("text") or p.get("narration_text") or ""),
                face=str(p.get("face") or "talking"),
                beat_index=idx,
            )

    print(f"[AI Scene Composer] Generated custom SVG + full-body acting for {enriched}/{len(plan)} beats.", flush=True)
    return enriched
