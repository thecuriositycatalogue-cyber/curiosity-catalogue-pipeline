#!/usr/bin/env python3
"""Auto-refill topics.json and generate complete episode packages via the Gemini API free tier.

Keeps the daily YouTube pipeline running indefinitely while reserving 100% of
Cloudflare Workers AI quota for images and thumbnails.

Behavior:
  1. Counts pending topics in topics.json. If pending >= --min-pending (default 2),
     exits cleanly (status 0) without calling YouTube or Gemini APIs.
  2. Fetches ALL existing video titles from The Curiosity Catalogue via YouTube Data API
     (reusing pick_next_topic.fetch_channel_videos) plus all local titles/slugs in topics.json.
  3. Calls Gemini Developer API (gemini-3.8-flash, falling back to gemini-3.5-flash
     on 429/errors) to propose brand-new high-CTR human psychology / evolutionary behavior
     topics that pass our two-layer duplicate check (SequenceMatcher < 0.70 + low keyword overlap).
  4. For each accepted topic (up to --count, default 5), generates and validates:
       - projects/<slug>/script.json (9-14 min pacing, ~60-66 sentences, universal phrasing, locked narrator)
       - projects/<slug>/scenes_prompts.json (cleaned single-setting colored Ink Explainer prompts, zero text)
       - projects/<slug>/metadata.json (SEO title, hook, chapters, tags, 2-4 word thumbnail hook)
  5. Appends accepted topics as 'pending' to topics.json.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import sys
from typing import Any
from urllib import error as urllib_error
from urllib import request as urllib_request

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import build_audio  # noqa: E402
import generate_frames as gf  # noqa: E402
import pick_next_topic as pnt  # noqa: E402
import thumbnail_builder as tb  # noqa: E402
import upload_youtube as uy  # noqa: E402

try:
    from scripts.script_doctor import SCREENWRITER_BLUEPRINT, doctor_script_data
except Exception:
    try:
        from script_doctor import SCREENWRITER_BLUEPRINT, doctor_script_data
    except Exception:
        SCREENWRITER_BLUEPRINT = ''
        doctor_script_data = None


BASE_DIR = SCRIPT_DIR.parent
DEFAULT_TOPICS_FILE = BASE_DIR / "topics.json"
DEFAULT_PROJECTS_DIR = BASE_DIR / "projects"
DEFAULT_CLIENT_SECRETS = BASE_DIR / "client_secrets.json"
DEFAULT_TOKEN_FILE = BASE_DIR / "token.json"

DEFAULT_MIN_PENDING = 2
DEFAULT_REFILL_COUNT = 5
DEFAULT_PRIMARY_MODEL = "gemini-3.8-flash"
DEFAULT_FALLBACK_MODEL = "gemini-3.5-flash"
GEMINI_ENDPOINT_TEMPLATE = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

VALID_LAYOUTS = (
    "full_scene_action",
    "closeup_reaction",
    "big_stat",
    "simple_chart",
    "contrast_verdict",
    "giant_metaphor",
)
VALID_ACTIONS = {
    "talking_explain",
    "pointing_chart",
    "thinking_scratch",
    "shocked_recoil",
    "slumped_exhausted",
    "frantic_typing",
    "walking_in",
}
VALID_STAGES = ("stage_white_grey", "stage_white_tan")
VALID_SFX = {None, "thud", "whoosh", "ding", "scratch"}
VALID_PLAYLISTS = ("Brain & Focus", "Evolutionary Psychology", "Human Behavior")

UNIVERSAL_REPLACEMENTS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bacross\s+America\b", re.IGNORECASE), "everywhere"),
    (re.compile(r"\bin\s+America\b", re.IGNORECASE), "around the world"),
    (re.compile(r"\bAmerican\s+offices\b", re.IGNORECASE), "modern offices"),
    (re.compile(r"\bAmerican\s+households\b", re.IGNORECASE), "households everywhere"),
    (re.compile(r"\bAmerican\s+work\s+culture\b", re.IGNORECASE), "modern work culture"),
    (re.compile(r"\bAmericans\b", re.IGNORECASE), "people around the world"),
    (re.compile(r"\bAmerican\b", re.IGNORECASE), "modern"),
    (re.compile(r"\bAmerica\b", re.IGNORECASE), "around the world"),
    (re.compile(r"\bUnited\s+States\b", re.IGNORECASE), "around the world"),
    (re.compile(r"\bU\.S\.\s*", re.IGNORECASE), ""),
    (re.compile(r"\bUSA\b"), "everywhere"),
    (re.compile(r"\bUS\s+workday\b"), "workday"),
    (re.compile(r"\bUS\b"), "modern"),
)

REGION_CHECK_PATTERN = re.compile(r"\b(America|Americans|American|United States|USA|U\.S\.|US)\b")


def _slugify(text: str, max_len: int = 56) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug[:max_len].strip("-") or "psychology-episode"


def _universalize_text(text: str) -> str:
    cleaned = str(text or "")
    for pat, repl in UNIVERSAL_REPLACEMENTS:
        cleaned = pat.sub(repl, cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _strip_json_fences(raw_text: str) -> str:
    stripped = raw_text.strip()
    match = re.match(r"^```(?:json)?\s*\n(.*)\n```\s*$", stripped, flags=re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return stripped


def _extract_gemini_text(response_bytes: bytes) -> str:
    payload = json.loads(response_bytes.decode("utf-8"))
    candidates = payload.get("candidates") or []
    if not candidates:
        raise ValueError(f"Gemini response returned no candidates: {str(payload)[:240]}")
    parts = ((candidates[0].get("content") or {}).get("parts")) or []
    text_chunks = [str(p.get("text") or "") for p in parts if isinstance(p, dict) and p.get("text")]
    combined = "\n".join(text_chunks).strip()
    if not combined:
        raise ValueError(f"Gemini candidate missing text content: {str(candidates[0])[:240]}")
    return _strip_json_fences(combined)


def call_gemini_json(
    prompt: str,
    *,
    api_key: str,
    primary_model: str = DEFAULT_PRIMARY_MODEL,
    fallback_model: str = DEFAULT_FALLBACK_MODEL,
    temperature: float = 0.75,
    timeout_sec: float = 120.0,
    opener: Any = None,
) -> dict[str, Any] | list[Any]:
    """Call Gemini generateContent expecting JSON, falling back cleanly on 429/errors."""
    if not api_key or not api_key.strip():
        raise RuntimeError(
            "GEMINI_API_KEY is missing or empty. Set it via: "
            "gh secret set GEMINI_API_KEY --repo thecuriositycatalogue-cyber/curiosity-catalogue-pipeline"
        )

    fetch = opener or urllib_request.urlopen
    models_to_try = [primary_model]
    if fallback_model and fallback_model != primary_model:
        models_to_try.append(fallback_model)

    body = json.dumps(
        {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": temperature,
                "responseMimeType": "application/json",
            },
        }
    ).encode("utf-8")

    last_err: Exception | None = None
    for idx, model_name in enumerate(models_to_try):
        url = GEMINI_ENDPOINT_TEMPLATE.format(model=model_name)
        req = urllib_request.Request(
            url,
            data=body,
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": api_key.strip(),
            },
            method="POST",
        )
        try:
            with fetch(req, timeout=timeout_sec) as resp:
                raw_bytes = resp.read()
            raw_json = _extract_gemini_text(raw_bytes)
            parsed = json.loads(raw_json)
            if idx > 0:
                print(f"Gemini succeeded using fallback model '{model_name}'.", flush=True)
            return parsed
        except urllib_error.HTTPError as err:
            last_err = err
            print(
                f"Warning: Gemini model '{model_name}' failed with HTTP {err.code} ({err.reason})."
                + (" Falling back..." if idx + 1 < len(models_to_try) else ""),
                file=sys.stderr,
                flush=True,
            )
        except (urllib_error.URLError, TimeoutError, OSError, ValueError, json.JSONDecodeError) as err:
            last_err = err
            print(
                f"Warning: Gemini model '{model_name}' failed ({err})."
                + (" Falling back..." if idx + 1 < len(models_to_try) else ""),
                file=sys.stderr,
                flush=True,
            )

    raise RuntimeError(f"All Gemini API models failed ({models_to_try}): {last_err}")


def _titles_from_payload(payload: Any, cap: int = 10) -> list[str]:
    """Collect title-ish strings from weekly analytics/outlier JSON of any schema."""
    found: list[str] = []

    def _walk(node: Any) -> None:
        if len(found) >= cap:
            return
        if isinstance(node, dict):
            for key in ("title", "video_title", "name"):
                val = node.get(key)
                if isinstance(val, str) and val.strip():
                    found.append(val.strip())
                    break
            for val in node.values():
                _walk(val)
        elif isinstance(node, list):
            for item in node:
                _walk(item)

    _walk(payload)
    seen: set[str] = set()
    unique: list[str] = []
    for t in found:
        low = t.lower()
        if low not in seen:
            seen.add(low)
            unique.append(t)
    return unique


def load_growth_signals_text(*, ideas_dir: Path = Path("ideas")) -> str:
    """Closed-loop growth signals (v2 integration): feed weekly analytics/outlier
    artifacts (ideas/latest_*.json, data/performance_memory.json) into topic refill
    so proven outlier angles get favoured instead of being collected and ignored."""
    sections: list[str] = []
    for label, rel in (
        ("Top outlier angles (weekly scout)", ideas_dir / "latest_outliers.json"),
        ("Our recent videos (weekly analytics)", ideas_dir / "latest_analytics.json"),
        ("Performance memory", Path("data/performance_memory.json")),
    ):
        titles: list[str] = []
        try:
            if rel.exists():
                titles = _titles_from_payload(json.loads(rel.read_text(encoding="utf-8")))
        except Exception:
            titles = []
        if titles:
            sections.append(f"{label}:\n" + "\n".join(f"- {t}" for t in titles))
    return "\n\n".join(sections)


def build_ideas_prompt(existing_titles: list[str], request_count: int, growth_signals: str = "") -> str:
    avoid_list = "\n".join(f"- {t}" for t in existing_titles[:150])
    growth_section = (
        f"CLOSED-LOOP GROWTH SIGNALS (weekly YouTube analytics + outlier scout; favour adjacent proven angles, avoid repeating underperformers):\n{growth_signals}\n\n"
        if growth_signals
        else ""
    )
    return (
        "You are the head producer for 'The Curiosity Catalogue', a faceless 2D stickman explainer "
        "YouTube channel covering human psychology, everyday brain glitches, and evolutionary behavior.\n\n"
        f"Generate exactly {request_count} BRAND-NEW, high-CTR video ideas that are completely distinct "
        "from ALL existing titles below (no reworded repeats or overlapping concepts).\n\n"
        "STRICT RULES (MONETIZATION & HIGH-CTR OPTIMIZED):\n"
        "- Universal global appeal (NO mentions of America, Americans, or US).\n"
        "- Mass-relatable human psychology, strange brain/body glitches, or hidden survival instincts everyone immediately recognizes.\n"
        "- Title: punchy, curiosity-gap YouTube title strictly under 58 characters (zero dry academic phrasing; e.g., 'Why You Always Wake Up Before Your Alarm', 'Why Your Brain Invents Fake Scenarios at Night').\n"
        "- slug: lowercase kebab-case slug derived from the core idea.\n"
        "- hook: 1-2 visceral second-person sentences dropping the viewer straight into the moment (no 'welcome back').\n"
        "- thumbnail_hook: 2-3 chunky uppercase words that COMPLEMENT the title without repeating it (Ink Explainer style: 'NO JOBS', 'COZY INSIDE?', 'BRAIN LIED?', '3 AM BUG').\n"
        "- playlist: one of 'Brain & Focus', 'Evolutionary Psychology', 'Human Behavior'.\n\n"
        f"{growth_section}"
        "EXISTING TITLES TO AVOID:\n"
        f"{avoid_list or '- (none)'}\n\n"
        'Return ONLY a JSON object with this exact shape:\n'
        '{"ideas": [{"slug": "...", "title": "...", "hook": "...", "thumbnail_hook": "...", "playlist": "..."}]}'
    )


VISUAL_ACTION_RULES = (
    (SCREENWRITER_BLUEPRINT + "\n" if SCREENWRITER_BLUEPRINT else "")
    + "Write every beat with concrete physical character actions and vivid environments "
    "(sleeping -> jolting awake, awkwardly waving in a hallway, cringing and clutching head, "
    "scrolling a phone at night, running, typing at a desk, tossing money, or inspecting a glowing brain) "
    "so the 30fps animation engine changes pose, expression, and camera every 2-3 seconds."
)


def build_episode_prompt(topic: dict[str, Any]) -> str:
    return (
        "Write a complete YouTube script + visual storyboard + SEO metadata package for "
        "'The Curiosity Catalogue', a 2D Ink Explainer-style stickman psychology channel.\n\n"
        f"Topic Title: {topic['title']}\n"
        f"Slug: {topic['slug']}\n"
        f"Opening Hook: {topic['hook']}\n"
        f"Thumbnail Hook (A): {topic.get('thumbnail_hook', 'BRAIN GLITCH?')}\n"
        f"Playlist: {topic.get('playlist', 'Human Behavior')}\n\n"
        "HARD REQUIREMENTS (10-12 MIN RETENTION SWEET SPOT):\n"
        "- Length: 60 to 68 sentences totaling ~1,450 to 1,750 spoken words (tight 10-12 minute pacing — never bloated 20-minute filler).\n"
        "- Hook & Pattern Interrupts: Open in 0-15 seconds with a visceral relatable moment and an open curiosity loop. Re-hook the viewer every ~60 seconds with a surprising twist or rhetorical question.\n"
        "- Native Engagement CTAs: Include 1 natural midpoint relatability check-in ('If this has ever happened to you, hit like so I know I am not the only one') and a closing topic-specific comment question + warm subscribe CTA.\n"
        "- Structure: 5 Acts (1: visceral 0-15s hook & tension; 2: real psychology/evolutionary mechanism; "
        "3: vivid everyday examples & plot twist; 4: 3 quick practical resets; 5: memorable takeaway, comment question & subscribe CTA).\n"
        "- Voice: ONE locked consistent narrator ('narrator') across every sentence.\n"
        "- Write for the Ear (Kokoro-ONNX): Write every sentence purely for spoken narration. Spell out all times, years, numbers, ranges, symbols, percentages, currencies, and abbreviations in natural spoken words (e.g., 'ten fifteen in the morning', 'nineteen fifty-six', 'seven plus or minus two', 'forty percent', 'for example'). Avoid colons, semicolons, slashes, parentheses, ampersands, and raw digits inside narration text so the voiceover flows naturally with zero robotic pauses.\n"
        "- Subtle Orpheus Emotion Tags: You may embed inline tags `<chuckle>`, `<sigh>`, `<gasp>`, `<laugh>`, or `<groan>` ONLY on beats where the narration genuinely calls for an emotional reaction (max ~1-2 tags per minute; never force tags onto neutral sentences). Tags are kept for Orpheus TTS and automatically stripped from captions and Kokoro fallback.\n"
        "- Language: Pure US English spelling, universal global audience — ZERO mentions of America, Americans, American, United States, or US.\n"
        "- Visuals: For each sentence, provide 2 short clean visual beats (3 on sentence 1). Each beat needs:\n"
        "  * action: one of talking_explain, pointing_chart, thinking_scratch, shocked_recoil, slumped_exhausted, frantic_typing, walking_in\n"
        "  * prop_type: simple 1-2 word noun\n"
        "  * label: 2-4 uppercase words (metadata callout only, NOT drawn by AI)\n"
        "  * scene_prompt: ONE simple logical flat-colored 2D comic setting (e.g. simple pastel bedroom, sunny sidewalk, cozy cafe, calm studio) "
        "with expressive round-head stickman action and minimal props. NO text, NO words, NO letters, NO numbers, NO speech bubbles, "
        "NO thought bubbles, NO white void backgrounds, NO dark blue backgrounds, NO split panels.\n"
        "  * animate: boolean (true | false). Set true ONLY on scenes where a character or subject physically moves, gestures, or interacts, "
        "spread roughly evenly across the video (~1 per minute, capped at min(15, max(1, int(estimated_duration_minutes)))). "
        "Set false on all other scenes (they render with crisp 1920x1080 Ken Burns / punch-in crops).\n"
        "- Chapters: 5 chapters with exact verbatim 'match' phrases copied from the sentences.\n"
        "- SEO: description_hook (first 2 lines MUST contain every word from all 3 target_queries), 12-15 tags (<450 chars total), "
        "comment_hook, and 3 ab_variants with 2-4 word uppercase headlines.\n\n"
        "Return ONLY valid JSON matching:\n"
        "{\n"
        '  "sentences": [{"act": 1, "sfx": "thud", "text": "...", "beats": [{"action": "thinking_scratch", "prop_type": "clock", "label": "SHORT TAG", "scene_prompt": "...", "animate": false}]}],\n'
        '  "metadata": {\n'
        '    "description_hook": "...",\n'
        '    "chapters": [{"timestamp": "00:00", "title": "...", "match": "..."}],\n'
        '    "description_body": "...",\n'
        '    "tags": ["..."],\n'
        '    "target_queries": ["...", "...", "..."],\n'
        '    "playlist": "Human Behavior",\n'
        '    "comment_hook": "...",\n'
        '    "ab_variants": [{"variant": "A", "title": "...", "headline": "..."}, {"variant": "B", "title": "...", "headline": "..."}, {"variant": "C", "title": "...", "headline": "..."}]\n'
        "  }\n"
        "}\n\n"
        f"{VISUAL_ACTION_RULES}"
    )


def _clamp_thumb_hook(raw_hook: str, fallback_title: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9=? '!+-]+", " ", str(raw_hook or "")).strip().upper()
    words = cleaned.split()
    if 1 <= len(words) <= 4:
        return tb.validate_headline_word_count(" ".join(words))
    stop = {"why", "you", "your", "the", "a", "an", "in", "on", "of", "to", "for", "at", "and", "is", "are", "so"}
    fallback_words = [w.upper() for w in re.findall(r"[A-Za-z]+", fallback_title) if w.lower() not in stop][:3]
    if not fallback_words:
        return "BRAIN GLITCH?"
    hook = " ".join(fallback_words)
    if not hook.endswith(("?", "!")):
        hook += "?"
    return tb.validate_headline_word_count(hook)


def _fmt_mmss(sec: float) -> str:
    s = max(0, int(round(sec)))
    return f"{s // 60:02d}:{s % 60:02d}"


def normalize_episode_package(
    topic: dict[str, Any],
    raw_episode: dict[str, Any],
    *,
    projects_dir: Path = DEFAULT_PROJECTS_DIR,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Normalize and sanitize Gemini episode output into exact pipeline-valid JSON payloads."""
    slug = str(topic["slug"]).strip()
    title = _universalize_text(str(topic["title"]).strip())
    thumb_hook_a = _clamp_thumb_hook(str(topic.get("thumbnail_hook") or ""), title)
    default_playlist = str(topic.get("playlist") or "Human Behavior")
    if default_playlist not in VALID_PLAYLISTS:
        default_playlist = "Human Behavior"

    raw_sentences = list(raw_episode.get("sentences") or [])
    if len(raw_sentences) < 40:
        raise ValueError(f"Generated episode '{slug}' has too few sentences ({len(raw_sentences)}; expected >= 40).")

    sentences_out: list[dict[str, Any]] = []
    beats_out: list[dict[str, Any]] = []
    scenes_out: list[dict[str, Any]] = []

    beat_id = 0
    prev_layout: str | None = None
    layout_cursor = 0
    total_words = 0

    for s_idx, raw_s in enumerate(raw_sentences, start=1):
        text = _universalize_text(str(raw_s.get("text") or "").strip())
        if not text:
            continue
        act = int(raw_s.get("act") or min(5, 1 + (s_idx - 1) * 5 // max(1, len(raw_sentences))))
        act = max(1, min(5, act))
        stage = VALID_STAGES[0 if act in {1, 3, 5} else 1]
        raw_sfx = raw_s.get("sfx")
        sfx = str(raw_sfx).strip().lower() if raw_sfx else None
        if sfx not in VALID_SFX:
            sfx = None

        raw_beats = list(raw_s.get("beats") or [])
        desired_parts = 3 if s_idx == 1 else 2
        while len(raw_beats) < desired_parts:
            raw_beats.append({})
        raw_beats = raw_beats[:desired_parts]

        beat_ids: list[int] = []
        wc = len(text.split())
        total_words += wc

        for p_idx, rb in enumerate(raw_beats):
            beat_id += 1
            beat_ids.append(beat_id)

            layout = VALID_LAYOUTS[layout_cursor % len(VALID_LAYOUTS)]
            if layout == prev_layout:
                layout_cursor += 1
                layout = VALID_LAYOUTS[layout_cursor % len(VALID_LAYOUTS)]
            layout_cursor += 1
            prev_layout = layout

            action = str(rb.get("action") or "talking_explain").strip().lower()
            if action not in VALID_ACTIONS:
                action = "talking_explain"
            framing = "closeup" if layout == "closeup_reaction" else ("right" if beat_id % 3 == 0 else "left")
            prop_type = _universalize_text(str(rb.get("prop_type") or "desk").strip())[:40] or "desk"
            raw_label = re.sub(r"[^A-Za-z0-9 ?!+-]+", " ", str(rb.get("label") or "")).strip().upper()
            label_words = raw_label.split()[:4]
            label = " ".join(label_words) if label_words else "KEY IDEA"

            beats_out.append(
                {
                    "beat_id": beat_id,
                    "sentence_id": s_idx,
                    "part_index": p_idx,
                    "part_total": len(raw_beats),
                    "act": act,
                    "stage": stage,
                    "speaker": "narrator",
                    "layout": layout,
                    "action": action,
                    "framing": framing,
                    "prop_type": prop_type,
                    "label": label,
                    "text": text,
                    "scene_svg": f"scenes/beat_{beat_id:04d}_f1.svg",
                    "sfx": sfx if p_idx == 0 else None,
                }
            )

            raw_scene = str(rb.get("scene_prompt") or "").strip()
            if not raw_scene:
                raw_scene = (
                    f"simple flat-colored cozy studio room with open breathing room, "
                    f"expressive round-head stickman {action.replace('_', ' ')} near a {prop_type}"
                )
            clean_scene = gf.sanitize_scene_prompt_no_text(_universalize_text(raw_scene))
            if len(clean_scene) < 25:
                clean_scene = (
                    f"simple flat-colored pastel room with open breathing room, "
                    f"expressive round-head stickman {action.replace('_', ' ')} near a {prop_type}"
                )
            scenes_out.append(
                {
                    "scene_id": beat_id,
                    "beat_id": beat_id,
                    "filename": gf.format_scene_filename(beat_id),
                    "bg": "light",
                    "prompt": clean_scene,
                    "narration_text": text,
                    "animate": bool(rb.get("animate", False)),
                }
            )

        sentences_out.append(
            {
                "sentence_id": s_idx,
                "act": act,
                "stage": stage,
                "sfx": sfx,
                "speaker": "narrator",
                "text": text,
                "word_count": wc,
                "beat_ids": beat_ids,
            }
        )

    # Verify zero explicit America/US mentions survived anywhere.
    for s in sentences_out:
        if REGION_CHECK_PATTERN.search(s["text"]):
            raise ValueError(f"Region mention remained in {slug} sentence {s['sentence_id']}: {s['text']}")

    est_duration_min = gf.estimate_duration_minutes(beats_out, total_words=total_words)
    scenes_out, anim_report = gf.enforce_animate_budget(
        scenes_out,
        estimated_duration_minutes=est_duration_min,
        beats=beats_out,
    )
    anim_by_beat = {int(sc["beat_id"]): bool(sc["animate"]) for sc in scenes_out}
    for b in beats_out:
        b["animate"] = anim_by_beat.get(int(b["beat_id"]), False)

    script_payload = {
        "slug": slug,
        "channel": "The Curiosity Catalogue",
        "title": title,
        "sentence_count": len(sentences_out),
        "visual_beat_count": len(beats_out),
        "total_words": total_words,
        "uk_spelling_hits": [],
        "sentences": sentences_out,
        "beats": beats_out,
    }

    seed = gf.derive_project_seed(projects_dir / slug)
    prompts_payload = {
        "style_lock": gf.VISUAL_BIBLE_BASE,
        "light_background": gf.VISUAL_BIBLE_LIGHT_BG,
        "dark_background": gf.VISUAL_BIBLE_DARK_BG,
        "seed": seed,
        "estimated_duration_minutes": anim_report["estimated_duration_minutes"],
        "max_animated": anim_report["max_animated"],
        "scenes": scenes_out,
    }

    raw_meta = dict(raw_episode.get("metadata") or {})
    playlist = str(raw_meta.get("playlist") or default_playlist)
    if playlist not in VALID_PLAYLISTS:
        playlist = default_playlist

    desc_hook = _universalize_text(str(raw_meta.get("description_hook") or topic.get("hook") or title))
    target_queries = [
        _universalize_text(str(q).strip())
        for q in (raw_meta.get("target_queries") or [])
        if str(q).strip()
    ][:3]
    if len(target_queries) < 3:
        fallback_q = " ".join(re.findall(r"[a-z]+", title.lower())[:4])
        while len(target_queries) < 3:
            target_queries.append(fallback_q or "human psychology")

    # Guarantee every target_query word appears in title + first 2 lines of description_hook
    missing_words = []
    first_two = " ".join(desc_hook.splitlines()[:2])
    haystack = f"{title} {first_two}".lower()
    for q in target_queries:
        for w in q.lower().split():
            if w not in haystack and w not in missing_words:
                missing_words.append(w)
    if missing_words:
        desc_hook = f"{desc_hook}\nExplore {' '.join(missing_words)} through clear stickman psychology."

    # Build 5 verified chapters snapped to sentence boundaries
    full_text_low = " ".join(s["text"] for s in sentences_out).lower()
    chapters_out: list[dict[str, str]] = []
    for ch in list(raw_meta.get("chapters") or [])[:5]:
        if not isinstance(ch, dict):
            continue
        ch_title = _universalize_text(str(ch.get("title") or "").strip())
        ch_match = _universalize_text(str(ch.get("match") or "").strip())
        ch_ts = str(ch.get("timestamp") or "00:00").strip()
        if ch_title and ch_match and ch_match.lower() in full_text_low:
            chapters_out.append({"timestamp": ch_ts, "title": ch_title, "match": ch_match})
    if len(chapters_out) < 3:
        chapters_out = []
        cum_words = 0
        seen_acts: set[int] = set()
        act_titles = {
            1: "The Everyday Brain Glitch",
            2: "What Research Reveals",
            3: "Why Your Brain Does This",
            4: "3 Practical Resets",
            5: "The Bigger Takeaway",
        }
        for s in sentences_out:
            act = s["act"]
            if act not in seen_acts:
                seen_acts.add(act)
                match_words = " ".join(s["text"].split()[:4]).strip(" ,.;:!?\"'")
                chapters_out.append(
                    {
                        "timestamp": "00:00" if act == 1 else _fmt_mmss(cum_words / 2.35),
                        "title": act_titles.get(act, f"Part {act}"),
                        "match": match_words,
                    }
                )
            cum_words += s["word_count"]
    else:
        chapters_out[0]["timestamp"] = "00:00"

    raw_tags = [str(t).strip() for t in (raw_meta.get("tags") or []) if str(t).strip()]
    if "The Curiosity Catalogue" not in raw_tags:
        raw_tags.append("The Curiosity Catalogue")
    tags = uy.trim_tags_under_limit(raw_tags[:15], max_chars=495)
    while len(tags) < 5:
        for fallback_tag in ("human psychology", "evolutionary psychology", "brain science", "human behavior", "stickman explainer"):
            if fallback_tag not in tags:
                tags.append(fallback_tag)
                if len(tags) >= 5:
                    break
    tags = uy.trim_tags_under_limit(tags, max_chars=495)

    raw_ab = list(raw_meta.get("ab_variants") or [])
    ab_variants: list[dict[str, str]] = []
    fallback_hooks = [thumb_hook_a, "NOT YOUR FAULT", "BRAIN GLITCH?"]
    for idx, var_letter in enumerate(("A", "B", "C")):
        src_v = raw_ab[idx] if idx < len(raw_ab) and isinstance(raw_ab[idx], dict) else {}
        v_title = _universalize_text(str(src_v.get("title") or title))[:100]
        v_head = _clamp_thumb_hook(str(src_v.get("headline") or fallback_hooks[idx]), v_title)
        ab_variants.append(
            {
                "variant": var_letter,
                "title": v_title,
                "thumbnail": f"{slug}_thumb_{var_letter}.png",
                "headline": v_head,
            }
        )

    metadata_payload = {
        "slug": slug,
        "channel": "The Curiosity Catalogue",
        "title": title[:100],
        "description_hook": desc_hook,
        "chapters": chapters_out,
        "description_body": _universalize_text(
            str(raw_meta.get("description_body") or f"In this episode of The Curiosity Catalogue, we unpack {title.lower()}.")
        ),
        "tags": tags,
        "target_queries": target_queries,
        "category_id": "27",
        "privacy": "private",
        "language": "en-US",
        "playlist": playlist,
        "comment_hook": _universalize_text(
            str(raw_meta.get("comment_hook") or "Does your brain do this too? Tell us in the comments!")
        ),
        "ab_variants": ab_variants,
    }

    return script_payload, prompts_payload, metadata_payload


def validate_written_episode(proj_dir: Path) -> None:
    """Validate an episode directory against all pipeline loaders."""
    sentences, beats_by_sent = build_audio.load_script_units(proj_dir)
    total_beats = sum(len(v) for v in beats_by_sent.values())
    entries, _seed, _pp = gf.load_or_create_scene_prompts(proj_dir, write_missing=False)
    if len(entries) != total_beats:
        raise ValueError(f"{proj_dir.name}: scenes count ({len(entries)}) != beats count ({total_beats})")
    if len(sentences) < 40:
        raise ValueError(f"{proj_dir.name}: too few sentences ({len(sentences)})")
    specs = tb.default_specs_for_slug(proj_dir.name, base_dir=proj_dir.parent.parent)
    if len(specs) != 3:
        raise ValueError(f"{proj_dir.name}: expected 3 thumbnail specs, got {len(specs)}")
    meta = uy.load_project_metadata(proj_dir / "metadata.json")
    if not meta.get("title") or "Chapters:\n00:00 " not in meta.get("description", ""):
        raise ValueError(f"{proj_dir.name}: metadata.json failed description/chapters validation")


def refill_queue(
    *,
    topics_file: Path = DEFAULT_TOPICS_FILE,
    projects_dir: Path = DEFAULT_PROJECTS_DIR,
    client_secrets: Path = DEFAULT_CLIENT_SECRETS,
    token_path: Path = DEFAULT_TOKEN_FILE,
    min_pending: int = DEFAULT_MIN_PENDING,
    count: int = DEFAULT_REFILL_COUNT,
    api_key: str | None = None,
    primary_model: str = DEFAULT_PRIMARY_MODEL,
    fallback_model: str = DEFAULT_FALLBACK_MODEL,
    skip_youtube: bool = False,
    dry_run: bool = False,
    opener: Any = None,
    youtube_client: Any = None,
) -> dict[str, Any]:
    """Refill topics.json and author complete validated episode packages if queue is low."""
    data, topics = pnt.load_topics_queue(topics_file)
    pending_count = sum(1 for t in topics if str(t.get("status") or "").strip().lower() in pnt.PENDING_STATUSES)
    print(f"Queue check: pending={pending_count}, min_pending={min_pending}, refill_count={count}", flush=True)

    if pending_count >= min_pending:
        print(f"Queue healthy ({pending_count} >= {min_pending}); skipping Gemini refill.", flush=True)
        return {"status": "skipped_sufficient", "pending_before": pending_count, "added": []}

    key = (api_key if api_key is not None else os.environ.get("GEMINI_API_KEY", "")).strip()
    if not key:
        raise RuntimeError(
            "GEMINI_API_KEY is missing or empty. Store it safely with:\n"
            "  gh secret set GEMINI_API_KEY --repo thecuriositycatalogue-cyber/curiosity-catalogue-pipeline"
        )

    # Gather two-layer deduplication reference list (local topics.json + live YouTube channel)
    reference_items: list[dict[str, Any]] = [
        {
            "source": "local_queue",
            "slug": str(t.get("slug") or "").strip(),
            "title": str(t.get("title") or "").strip(),
            "video_id": t.get("video_id"),
        }
        for t in topics
    ]
    yt_videos: list[dict[str, Any]] = []
    if not skip_youtube:
        yt = youtube_client
        if yt is None:
            yt = pnt._build_youtube_client(client_secrets, token_path)
        yt_videos = pnt.fetch_channel_videos(yt)
        reference_items.extend(yt_videos)

    existing_titles = sorted({str(it.get("title") or "").strip() for it in reference_items if it.get("title")})
    growth_signals = load_growth_signals_text()
    if growth_signals:
        print(f"Closed-loop growth signals loaded ({len(growth_signals.splitlines())} lines) for topic refill.", flush=True)
    ideas_prompt = build_ideas_prompt(existing_titles, request_count=count + 4, growth_signals=growth_signals)
    raw_ideas_resp = call_gemini_json(
        ideas_prompt,
        api_key=key,
        primary_model=primary_model,
        fallback_model=fallback_model,
        opener=opener,
    )
    raw_ideas = raw_ideas_resp.get("ideas", []) if isinstance(raw_ideas_resp, dict) else list(raw_ideas_resp)

    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    for cand in raw_ideas:
        if len(accepted) >= count:
            break
        if not isinstance(cand, dict):
            continue
        title = _universalize_text(str(cand.get("title") or "").strip())
        slug = _slugify(str(cand.get("slug") or title))
        if not title or not slug:
            continue
        if (projects_dir / slug).exists():
            rejected.append({"slug": slug, "title": title, "reason": "project_dir_exists"})
            continue

        candidate_entry = {
            "slug": slug,
            "title": title,
            "hook": _universalize_text(str(cand.get("hook") or "").strip()),
            "thumbnail_hook": _clamp_thumb_hook(str(cand.get("thumbnail_hook") or ""), title),
            "playlist": str(cand.get("playlist") or "Human Behavior").strip(),
        }
        match = pnt.check_candidate_against_existing(candidate_entry, reference_items)
        if match is not None:
            rejected.append({"slug": slug, "title": title, "reason": match["reason"], "matched_title": match["matched_title"]})
            print(f"Rejected duplicate idea '{slug}' ({title!r}) -> matched {match['matched_title']!r} ({match['reason']})", flush=True)
            continue

        accepted.append(candidate_entry)
        reference_items.append({"source": "accepted_batch", "slug": slug, "title": title, "video_id": None})

    if not accepted:
        raise RuntimeError(f"Gemini did not return any unique non-duplicate ideas (rejected={len(rejected)}).")

    added_records: list[dict[str, Any]] = []
    for item in accepted:
        slug = item["slug"]
        proj_dir = projects_dir / slug
        if dry_run:
            added_records.append({**item, "status": "pending", "dry_run": True})
            continue

        ep_prompt = build_episode_prompt(item)
        raw_ep = call_gemini_json(
            ep_prompt,
            api_key=key,
            primary_model=primary_model,
            fallback_model=fallback_model,
            temperature=0.70,
            opener=opener,
        )
        if not isinstance(raw_ep, dict):
            raise ValueError(f"Expected JSON object for episode '{slug}', got {type(raw_ep).__name__}")

        script_payload, prompts_payload, meta_payload = normalize_episode_package(
            item,
            raw_ep,
            projects_dir=projects_dir,
        )
        if doctor_script_data is not None and key:
            try:
                script_payload, _doc_rep = doctor_script_data(
                    script_payload, title=meta_payload.get("title", ""), api_key=key
                )
            except Exception as _doc_exc:
                print(f"Warning: script_doctor skipped during refill for {slug}: {_doc_exc}", file=sys.stderr)

        proj_dir.mkdir(parents=True, exist_ok=True)
        (proj_dir / "script.json").write_text(json.dumps(script_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        (proj_dir / "scenes_prompts.json").write_text(json.dumps(prompts_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        (proj_dir / "metadata.json").write_text(json.dumps(meta_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        validate_written_episode(proj_dir)

        topic_row = {
            "slug": slug,
            "title": meta_payload["title"],
            "hook": item["hook"],
            "thumbnail_hook": meta_payload["ab_variants"][0]["headline"],
            "status": "pending",
            "completed_at": None,
            "video_id": None,
        }
        topics.append(topic_row)
        added_records.append(topic_row)
        print(
            f"Generated & validated episode '{slug}' "
            f"(sentences={script_payload['sentence_count']}, words={script_payload['total_words']}, "
            f"scenes={len(prompts_payload['scenes'])}, thumbA={topic_row['thumbnail_hook']!r})",
            flush=True,
        )

    if not dry_run:
        pnt.save_topics_queue(topics_file, data)
        print(f"Appended {len(added_records)} new topic(s) to {topics_file}.", flush=True)

    summary_file = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_file and added_records:
        lines = [
            f"## Gemini Auto-Refill Complete (+{len(added_records)} episodes)",
            "",
            "| Slug | Title | Thumbnail Hook |",
            "|---|---|---|",
        ]
        for row in added_records:
            lines.append(f"| `{row['slug']}` | {row['title']} | **{row['thumbnail_hook']}** |")
        with open(summary_file, "a", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")

    return {
        "status": "refilled",
        "pending_before": pending_count,
        "youtube_videos_checked": len(yt_videos),
        "rejected": rejected,
        "added": added_records,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Auto-refill topics.json and generate validated episode packages via Gemini API free tier."
    )
    parser.add_argument("--topics-file", type=Path, default=DEFAULT_TOPICS_FILE)
    parser.add_argument("--projects-dir", type=Path, default=DEFAULT_PROJECTS_DIR)
    parser.add_argument("--client-secrets", type=Path, default=DEFAULT_CLIENT_SECRETS)
    parser.add_argument("--token", type=Path, default=DEFAULT_TOKEN_FILE)
    parser.add_argument("--min-pending", type=int, default=DEFAULT_MIN_PENDING)
    parser.add_argument("--count", type=int, default=DEFAULT_REFILL_COUNT)
    parser.add_argument("--model", default=DEFAULT_PRIMARY_MODEL)
    parser.add_argument("--fallback-model", default=DEFAULT_FALLBACK_MODEL)
    parser.add_argument("--skip-youtube", action="store_true", help="Skip live YouTube channel fetch (local dev/tests only)")
    parser.add_argument("--dry-run", action="store_true", help="Do not write project files or modify topics.json")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    refill_queue(
        topics_file=args.topics_file,
        projects_dir=args.projects_dir,
        client_secrets=args.client_secrets,
        token_path=args.token,
        min_pending=args.min_pending,
        count=args.count,
        primary_model=args.model,
        fallback_model=args.fallback_model,
        skip_youtube=args.skip_youtube,
        dry_run=args.dry_run,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
