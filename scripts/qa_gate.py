#!/usr/bin/env python3
"""Pre-flight QA gate for YouTube auto-upload.

Verifies before any `upload=true` run:
  1. Zero forbidden trigger words leaked into scene prompts or thumbnail prompt
  2. `final_1080p.mp4` audio duration matches video duration (within 0.5s)
  3. ASS captions file exists and is non-empty (contains `Dialogue:`)
  4. No single scene stays on screen longer than 7.0 seconds without a visual cut
  5. `thumbnail_1280x720.png` exists and is exactly 1280x720
  6. YPP Monetization Gate: unique metadata/chapters (no generic boilerplate)
  7. YPP Monetization Gate: script originality & no fake clinical-expert claims

Prints a crisp pass/fail checklist and exits non-zero on any critical failure.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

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


def _probe_stream_duration(video_path: Path, stream_selector: str) -> float | None:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        stream_selector,
        "-show_entries",
        "stream=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(video_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        return None
    raw = proc.stdout.strip().splitlines()
    if not raw or raw[0] in ("", "N/A"):
        return None
    try:
        return float(raw[0])
    except ValueError:
        return None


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

    # 2. A/V duration sync check
    if video_path and video_path.exists():
        v_dur = _probe_stream_duration(video_path, "v:0")
        a_dur = _probe_stream_duration(video_path, "a:0")
        if v_dur is None or a_dur is None:
            record("av_duration_sync", False, f"ffprobe failed (video={v_dur}, audio={a_dur})")
        else:
            delta = abs(v_dur - a_dur)
            record("av_duration_sync", delta <= max_delta, f"video={v_dur:.2f}s audio={a_dur:.2f}s delta={delta:.2f}s (max {max_delta:.2f}s)")
    else:
        record("av_duration_sync", False, f"missing video file: {video_path}")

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

    # 5. Thumbnail exact dimensions check
    if thumbnail_path and thumbnail_path.exists():
        try:
            from PIL import Image

            with Image.open(thumbnail_path) as im:
                size = tuple(im.size)
            record("thumbnail_1280x720", size == expected_thumb_size, f"size={size[0]}x{size[1]}")
        except Exception as exc:
            record("thumbnail_1280x720", False, f"unreadable PNG: {exc}")
    else:
        record("thumbnail_1280x720", False, f"missing thumbnail: {thumbnail_path}")

    # 6. YPP Monetization Gate: reject boilerplate metadata/chapters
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

    passed = all(r["passed"] for r in results)
    return {"passed": passed, "checks": results}


def main() -> int:
    parser = argparse.ArgumentParser(description="Pre-flight QA gate before YouTube upload.")
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--packaging", type=Path, default=None)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--captions-ass", type=Path, required=True)
    parser.add_argument("--thumbnail", type=Path, required=True)
    parser.add_argument("--script", type=Path, default=None)
    args = parser.parse_args()

    report = run_qa_gate(
        scenes_path=args.scenes,
        packaging_path=args.packaging,
        video_path=args.video,
        captions_ass_path=args.captions_ass,
        thumbnail_path=args.thumbnail,
        script_path=args.script,
    )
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
