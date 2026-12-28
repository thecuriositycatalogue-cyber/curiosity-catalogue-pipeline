#!/usr/bin/env python3
"""Full-Body Character Scene Acting Choreographer & Anti-Head-Bob Validator.

Replaces static head-bobbing with purposeful full-body physical acting on every beat:
  - stance: standing | walking | leaning_forward | sitting | crouching | recoiling | celebrating | slumped
  - locomotion: none | walk_in_left | walk_in_right | step_back | pace | lean_toward_prop
  - torso_lean_deg: clamped float in [-18.0, +18.0]
  - arm_left / arm_right: rest | point_prop | hold_prop | reach_prop | head_scratch | facepalm | shrug | cross_arms | gesture_explain | wave
  - gaze_target: camera | prop | co_char | up_think | down_cringe
  - lip_sync: bool (audio-driven mouth visemes)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

ACTING_SCHEMA_VERSION = "2.0"

VALID_STANCES = {
    "standing",
    "walking",
    "leaning_forward",
    "sitting",
    "crouching",
    "recoiling",
    "celebrating",
    "slumped",
}
VALID_LOCOMOTIONS = {
    "none",
    "walk_in_left",
    "walk_in_right",
    "step_back",
    "pace",
    "lean_toward_prop",
}
VALID_ARM_ACTIONS = {
    "rest",
    "point_prop",
    "hold_prop",
    "reach_prop",
    "head_scratch",
    "facepalm",
    "shrug",
    "cross_arms",
    "gesture_explain",
    "wave",
}
VALID_GAZES = {"camera", "prop", "co_char", "up_think", "down_cringe"}


def clamp_float(val: Any, lo: float, hi: float, default: float) -> float:
    try:
        return round(max(lo, min(hi, float(val))), 1)
    except (TypeError, ValueError):
        return default


def normalize_acting(raw: Any, *, fallback: dict[str, Any]) -> dict[str, Any]:
    """Validate and clamp an LLM or procedural acting block so daily runs never fail on partial JSON."""
    src = raw if isinstance(raw, dict) else {}
    stance = str(src.get("stance") or fallback["stance"]).strip().lower()
    if stance not in VALID_STANCES:
        stance = fallback["stance"]
    loco = str(src.get("locomotion") or fallback["locomotion"]).strip().lower()
    if loco not in VALID_LOCOMOTIONS:
        loco = fallback["locomotion"]
    arm_l = str(src.get("arm_left") or fallback["arm_left"]).strip().lower()
    if arm_l not in VALID_ARM_ACTIONS:
        arm_l = fallback["arm_left"]
    arm_r = str(src.get("arm_right") or fallback["arm_right"]).strip().lower()
    if arm_r not in VALID_ARM_ACTIONS:
        arm_r = fallback["arm_right"]
    gaze = str(src.get("gaze_target") or fallback["gaze_target"]).strip().lower()
    if gaze not in VALID_GAZES:
        gaze = fallback["gaze_target"]
    return {
        "acting_schema_version": ACTING_SCHEMA_VERSION,
        "stance": stance,
        "locomotion": loco,
        "torso_lean_deg": clamp_float(src.get("torso_lean_deg"), -18.0, 18.0, fallback["torso_lean_deg"]),
        "arm_left": arm_l,
        "arm_right": arm_r,
        "gaze_target": gaze,
        "lip_sync": bool(src.get("lip_sync", True)),
    }


def infer_beat_acting(
    text: str,
    *,
    prop: str = "none",
    face: str = "talking",
    beat_index: int = 0,
    has_co_char: bool = False,
) -> dict[str, Any]:
    """Deterministically choreograph physical full-body acting from narration cues (zero static head-bob)."""
    low = (text or "").lower()
    has_prop = prop not in ("", "none")

    if any(k in low for k in ("cringe", "embarrass", "awkward", "hate your own voice", "wince")):
        return normalize_acting(
            {
                "stance": "recoiling",
                "locomotion": "step_back",
                "torso_lean_deg": -10.0,
                "arm_left": "rest",
                "arm_right": "facepalm",
                "gaze_target": "down_cringe",
                "lip_sync": True,
            },
            fallback={"stance": "recoiling", "locomotion": "step_back", "torso_lean_deg": -10.0, "arm_left": "rest", "arm_right": "facepalm", "gaze_target": "down_cringe"},
        )
    if any(k in low for k in ("walk", "step into", "enter", "arrive", "pace", "run")):
        loco = "walk_in_left" if beat_index % 2 == 0 else "walk_in_right"
        return normalize_acting(
            {
                "stance": "walking",
                "locomotion": loco,
                "torso_lean_deg": 6.0,
                "arm_left": "gesture_explain",
                "arm_right": "hold_prop" if has_prop else "gesture_explain",
                "gaze_target": "prop" if has_prop else "camera",
                "lip_sync": True,
            },
            fallback={"stance": "walking", "locomotion": loco, "torso_lean_deg": 6.0, "arm_left": "gesture_explain", "arm_right": "gesture_explain", "gaze_target": "camera"},
        )
    if any(k in low for k in ("why", "ever wonder", "weird", "brain", "think", "imagine", "?")):
        return normalize_acting(
            {
                "stance": "leaning_forward",
                "locomotion": "lean_toward_prop" if has_prop else "none",
                "torso_lean_deg": 8.5,
                "arm_left": "head_scratch" if beat_index % 2 == 0 else "shrug",
                "arm_right": "point_prop" if has_prop else "gesture_explain",
                "gaze_target": "prop" if has_prop else "up_think",
                "lip_sync": True,
            },
            fallback={"stance": "leaning_forward", "locomotion": "none", "torso_lean_deg": 8.5, "arm_left": "head_scratch", "arm_right": "gesture_explain", "gaze_target": "up_think"},
        )
    if any(k in low for k in ("tired", "exhaust", "scroll", "couch", "bed", "sleep", "slump")):
        return normalize_acting(
            {
                "stance": "slumped",
                "locomotion": "none",
                "torso_lean_deg": -6.0,
                "arm_left": "rest",
                "arm_right": "hold_prop" if has_prop else "shrug",
                "gaze_target": "prop" if has_prop else "down_cringe",
                "lip_sync": True,
            },
            fallback={"stance": "slumped", "locomotion": "none", "torso_lean_deg": -6.0, "arm_left": "rest", "arm_right": "shrug", "gaze_target": "down_cringe"},
        )
    if any(k in low for k in ("shock", "wait", "actually", "turns out", "truth", "secret", "!")):
        return normalize_acting(
            {
                "stance": "celebrating" if face == "happy" else "leaning_forward",
                "locomotion": "lean_toward_prop" if has_prop else "step_back",
                "torso_lean_deg": 11.0,
                "arm_left": "gesture_explain",
                "arm_right": "point_prop" if has_prop else "wave",
                "gaze_target": "co_char" if has_co_char else ("prop" if has_prop else "camera"),
                "lip_sync": True,
            },
            fallback={"stance": "leaning_forward", "locomotion": "none", "torso_lean_deg": 11.0, "arm_left": "gesture_explain", "arm_right": "wave", "gaze_target": "camera"},
        )

    # Rotate purposeful acting presets across beats so consecutive scenes stay physically alive
    cycle = [
        ("leaning_forward", "lean_toward_prop" if has_prop else "none", 7.0, "gesture_explain", "point_prop" if has_prop else "gesture_explain", "prop" if has_prop else "camera"),
        ("standing", "pace", -4.0, "cross_arms", "hold_prop" if has_prop else "gesture_explain", "co_char" if has_co_char else "camera"),
        ("walking", "walk_in_right", 5.5, "shrug", "reach_prop" if has_prop else "wave", "prop" if has_prop else "up_think"),
        ("standing", "step_back", -5.0, "head_scratch", "point_prop" if has_prop else "gesture_explain", "camera"),
    ]
    st, lo, lean, al, ar, gz = cycle[beat_index % len(cycle)]
    return {
        "acting_schema_version": ACTING_SCHEMA_VERSION,
        "stance": st,
        "locomotion": lo,
        "torso_lean_deg": lean,
        "arm_left": al,
        "arm_right": ar,
        "gaze_target": gz,
        "lip_sync": True,
    }


def enrich_scenes_with_acting(scenes: list[dict[str, Any]]) -> int:
    """Attach validated full-body acting metadata to every scene in-place."""
    count = 0
    for idx, sc in enumerate(scenes):
        if not isinstance(sc, dict):
            continue
        text = str(sc.get("narration_text") or sc.get("text") or sc.get("prompt") or "")
        cs = sc.get("custom_scene") if isinstance(sc.get("custom_scene"), dict) else {}
        interact = cs.get("interact") if isinstance(cs.get("interact"), dict) else {}
        prop = str(interact.get("prop") or "none")
        face = str(sc.get("face") or cs.get("face") or "talking")
        has_co = bool(cs.get("co_char"))
        fallback = infer_beat_acting(text, prop=prop, face=face, beat_index=idx, has_co_char=has_co)
        existing = sc.get("acting") or cs.get("acting")
        acting = normalize_acting(existing, fallback=fallback)
        sc["acting"] = acting
        if cs:
            cs["acting"] = acting
        count += 1
    return count


def evaluate_acting_variety(scenes: list[dict[str, Any]], *, min_distinct_poses: int = 3) -> dict[str, Any]:
    """Anti-Head-Bob gate: verify scenes have diverse full-body acting rather than static head-bobbing."""
    acting_scenes = [
        (sc.get("acting") or (sc.get("custom_scene") or {}).get("acting"))
        for sc in scenes
        if isinstance(sc, dict)
    ]
    tagged = [a for a in acting_scenes if isinstance(a, dict) and a.get("acting_schema_version")]
    if not tagged:
        return {
            "applicable": False,
            "passed": True,
            "detail": "legacy script without acting_schema_version (soft-pass)",
        }

    stances = {str(a.get("stance") or "standing") for a in tagged}
    arm_combos = {(str(a.get("arm_left") or "rest"), str(a.get("arm_right") or "rest")) for a in tagged}
    distinct_poses = len({(a.get("stance"), a.get("arm_left"), a.get("arm_right")) for a in tagged})
    req = min(min_distinct_poses, max(1, len(tagged)))
    passed = distinct_poses >= req
    return {
        "applicable": True,
        "passed": passed,
        "tagged_scenes": len(tagged),
        "distinct_stances": len(stances),
        "distinct_arm_combos": len(arm_combos),
        "distinct_poses": distinct_poses,
        "required_min": req,
        "detail": (
            f"{distinct_poses} distinct full-body poses across {len(tagged)} scenes "
            f"(stances={len(stances)}, arms={len(arm_combos)}, min={req})"
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Enrich or audit full-body character scene acting in scenes JSON.")
    parser.add_argument("--scenes", type=Path, required=True, help="Path to scenes_prompts.json or scenes.json")
    parser.add_argument("--write", action="store_true", help="Write enriched acting blocks back to --scenes")
    args = parser.parse_args()

    raw = json.loads(args.scenes.read_text(encoding="utf-8"))
    scenes = raw.get("scenes", raw) if isinstance(raw, dict) else raw
    if not isinstance(scenes, list):
        raise SystemExit("Invalid scenes JSON structure.")
    if args.write:
        n = enrich_scenes_with_acting(scenes)
        args.scenes.write_text(json.dumps(raw, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[action_director] Enriched {n} scene(s) with full-body acting schema v{ACTING_SCHEMA_VERSION}.")
    report = evaluate_acting_variety(scenes)
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
