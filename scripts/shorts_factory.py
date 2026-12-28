#!/usr/bin/env python3
"""Daily 3 Shorts Factory (100% CPU, $0 cost).

Generates, renders (1080x1920 @ 30fps), thumbnails (1080x1920 CPU cover), and optionally
uploads 3 YouTube Shorts per day:
  - Slot 1 (Morning):  Standalone original psychology Short from shorts_queue.json
  - Slot 2 (Midday):   Long-video teaser Short with clickable full-video watch link
  - Slot 3 (Evening):  Standalone original psychology Short from shorts_queue.json

Auto-refills shorts_queue.json via free Gemini API when pending count drops below 5.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
BASE_DIR = SCRIPT_DIR.parent
# Move scripts/ to the END of sys.path so scripts/packaging.py never shadows PyPI's `packaging` library
sys.path = [p for p in sys.path if Path(p or ".").resolve() != SCRIPT_DIR]
sys.path.append(str(SCRIPT_DIR))

import cpu_thumbnails as ct  # noqa: E402

SHORT_W, SHORT_H = 1080, 1920
SHORT_FPS = 30
DEFAULT_SHORTS_QUEUE = BASE_DIR / "shorts_queue.json"
DEFAULT_TOPICS_FILE = BASE_DIR / "topics.json"
DEFAULT_OUTPUT_DIR = BASE_DIR / "output" / "shorts"

LIVE_LONG_FALLBACK: list[dict[str, str]] = [
    {
        "slug": "why-you-sound-smarter-in-your-head",
        "title": "Why You Sound Smarter in Your Head",
        "video_id": "62bPxQ0NMQU",
        "hook": "BRAIN VS MOUTH",
    },
    {
        "slug": "why-1-silent-pause-commands-any-room",
        "title": "Why 1 Silent Pause Commands Any Room",
        "video_id": "LMfv9H6VWR0",
        "hook": "SILENT POWER",
    },
    {
        "slug": "why-1-tiny-moment-makes-you-cry",
        "title": "Why 1 Tiny Moment Makes You Cry",
        "video_id": "vxAriqNvYk4",
        "hook": "TINY TRIGGER",
    },
]

GEMINI_MODELS = ("gemini-3.8-flash", "gemini-3.5-flash", "gemini-3.5-flash-lite")


def _call_gemini_json(prompt: str, api_key: str) -> dict[str, Any] | None:
    if not api_key:
        return None
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.75,
            "responseMimeType": "application/json",
        },
    }
    last_exc: Exception | None = None
    for model in GEMINI_MODELS:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            text = data["candidates"][0]["content"]["parts"][0]["text"]
            text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.S)
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                return parsed
        except Exception as exc:
            last_exc = exc
            continue
    print(f"[shorts_factory] Gemini API fallback ({last_exc})", file=sys.stderr, flush=True)
    return None


SHORT_MAX_ATTEMPTS = 3  # quarantine a Shorts queue item after this many failed renders/QA gates
_EXPRESSION_TAGS = {"shocked": "<gasp>", "stressed": "<sigh>", "curious": "<chuckle>"}


def _titles_from_payload(payload: Any, cap: int = 10) -> list[str]:
    """Collect title-ish strings from weekly analytics/outlier JSON of any schema
    (mirrors refill_queue._titles_from_payload without importing its heavy chain)."""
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


def load_short_growth_signals_text(*, ideas_dir: Path | None = None) -> str:
    """Closed-loop growth signals for Shorts refill/teaser picks.

    Mirrors refill_queue.load_growth_signals_text (weekly_growth_loop artifacts)
    so proven outlier angles and our own winners steer Shorts topics too.
    """
    ideas = ideas_dir or (BASE_DIR / "ideas")
    sections: list[str] = []
    for label, rel in (
        ("Top outlier angles (weekly scout)", ideas / "latest_outliers.json"),
        ("Our recent videos (weekly analytics)", ideas / "latest_analytics.json"),
        ("Performance memory", BASE_DIR / "data" / "performance_memory.json"),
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


def _analytics_views_index(*, ideas_dir: Path | None = None) -> dict[str, int]:
    """Map lower-cased title and video_id -> views from ideas/latest_analytics.json."""
    ideas = ideas_dir or (BASE_DIR / "ideas")
    index: dict[str, int] = {}
    try:
        payload = json.loads((ideas / "latest_analytics.json").read_text(encoding="utf-8"))
    except Exception:
        return index
    rows: list[Any] = []
    if isinstance(payload, dict):
        rows = list(payload.get("videos") or []) + list(payload.get("top_videos") or [])
    for row in rows:
        if not isinstance(row, dict):
            continue
        try:
            views = int(row.get("views") or row.get("view_count") or 0)
        except (TypeError, ValueError):
            views = 0
        for key in ("title", "video_title", "name", "video_id"):
            val = str(row.get(key) or "").strip()
            if val:
                index[val.lower()] = max(views, index.get(val.lower(), 0))
    return index


def _estimate_beats_duration(beats: list[dict[str, Any]]) -> float:
    """Rough spoken-duration estimate (matches the dry-run TTS timing model)."""
    total = 0.0
    for b in beats or []:
        words = len(str(b.get("text") or "").strip().split())
        total += max(1.2, words * 0.36)
    return round(total, 2)


def _trim_beats_to_duration(beats: list[dict[str, Any]], *, max_sec: float = 55.0) -> list[dict[str, Any]]:
    """Drop trailing sentences from later beats until the estimated read fits max_sec."""
    trimmed = [dict(b) for b in beats]
    while trimmed and _estimate_beats_duration(trimmed) > max_sec:
        # Trim the longest non-final beat first; never drop below 4 beats.
        if len(trimmed) <= 4:
            break
        idx = max(range(len(trimmed) - 1), key=lambda i: len(str(trimmed[i].get("text") or "").split()))
        text = str(trimmed[idx].get("text") or "").strip()
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
        if len(sentences) > 1:
            trimmed[idx]["text"] = " ".join(sentences[:-1])
        else:
            del trimmed[idx]
    return trimmed


def _normalize_short_beats(beats: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Guarantee every beat carries overlay/expression/prompt/action/prop for the
    director plan + scene composer (long-form beats carry scene_prompt/action/prop)."""
    normalized: list[dict[str, Any]] = []
    for b in beats or []:
        if not isinstance(b, dict) or not str(b.get("text") or "").strip():
            continue
        nb = dict(b)
        text = str(nb["text"]).strip()
        nb.setdefault("overlay", ct.derive_hook_words(text, max_words=3))
        expr = str(nb.get("expression") or "").strip().lower()
        nb["expression"] = expr if expr in _EXPRESSION_TAGS else "curious"
        if not str(nb.get("prompt") or "").strip():
            _act = str(nb.get("action") or "").strip()
            _prop = str(nb.get("prop") or "").strip()
            nb["prompt"] = f"{nb['overlay']} moment: {text[:90]}" + (f" Character action: {_act}." if _act else "") + (f" Key prop: {_prop}." if _prop and _prop != "none" else "")
        if not str(nb.get("action") or "").strip():
            nb["action"] = "explain_gesture"
        if not str(nb.get("prop") or "").strip():
            nb["prop"] = "none"
        normalized.append(nb)
    return normalized


def _lint_short_beats(beats: list[dict[str, Any]]) -> dict[str, Any]:
    try:
        from script_doctor import lint_script_humanity

        return lint_script_humanity(list(beats))
    except Exception as exc:  # noqa: BLE001
        return {"score": 100, "skipped": True, "error": str(exc)}


def _polish_short_beats(
    beats: list[dict[str, Any]],
    *,
    title: str,
    concept: str,
) -> list[dict[str, Any]]:
    """One Gemini rewrite pass when the humanity lint flags clichés / a weak open
    (long-form script_doctor parity, sized for 6-beat Shorts). Never fatal."""
    lint = _lint_short_beats(beats)
    if lint.get("skipped") or int(lint.get("score") or 100) >= 60 and not lint.get("cliche_hits") and not lint.get("weak_open"):
        return beats
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        return beats
    flags: list[str] = []
    if lint.get("weak_open"):
        flags.append("Beat 1 uses a weak AI opening; replace with a visceral cold-open moment from real life.")
    for hit in lint.get("cliche_hits") or []:
        flags.append(f"Beat {int(hit.get('scene_index', 0)) + 1}: remove AI cliche '{hit.get('phrase')}'.")
    if float(lint.get("sentence_burstiness_std") or 9) < 3.5:
        flags.append("Vary sentence lengths: mix 3-5 word punches with one longer setup line.")
    prompt = (
        f"Rewrite this 40-second YouTube Short script for '{title}' ({concept}) keeping the same facts and beat count.\n"
        f"Issues to fix:\n" + "\n".join(f"- {f}" for f in flags) + "\n"
        "Beat 1 must be a concrete moment or startling claim (never 'have you ever', 'ever wondered', 'picture this', 'did you know'). "
        "The final beat must echo the opening hook phrase so the Short loops. Keep 85-115 words total, warm conversational voice.\n"
        'Return strict JSON: {"beats": [{"text": "...", "overlay": "2-4 WORDS", "expression": "shocked|stressed|curious", '
        '"prompt": "concrete visual scene prompt", "action": "full-body action", "prop": "key prop or none"}]}'
    )
    parsed = _call_gemini_json(prompt, api_key)
    if not parsed or not isinstance(parsed.get("beats"), list) or len(parsed["beats"]) < 4:
        return beats
    new_beats = _normalize_short_beats([dict(b) for b in parsed["beats"] if isinstance(b, dict)])
    if len(new_beats) < 4:
        return beats
    new_lint = _lint_short_beats(new_beats)
    if int(new_lint.get("score") or 0) >= int(lint.get("score") or 0):
        print(f"[shorts_factory] Script polish: humanity {lint.get('score')} -> {new_lint.get('score')}", flush=True)
        return new_beats
    return beats


def auto_refill_shorts_queue(queue_path: Path, min_pending: int = 5) -> None:
    data = json.loads(queue_path.read_text(encoding="utf-8"))
    shorts = list(data.get("shorts") or [])
    pending = [s for s in shorts if s.get("status", "pending") == "pending"]
    if len(pending) >= min_pending:
        return

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        return

    existing_slugs = {str(s.get("slug") or "") for s in shorts}
    existing_titles = sorted({str(s.get("title") or "").strip() for s in shorts if str(s.get("title") or "").strip()})
    growth_signals = load_short_growth_signals_text()
    growth_section = (
        f"CLOSED-LOOP GROWTH SIGNALS (weekly YouTube analytics + outlier scout; favour adjacent proven angles):\n{growth_signals}\n\n"
        if growth_signals
        else ""
    )
    prompt = (
        "Generate 8 completely original 40-second YouTube Shorts psychology concepts for "
        "'The Curiosity Catalogue'. Avoid repeating these slugs: "
        f"{sorted(existing_slugs)[:30]}. Avoid repeating or rewording these existing titles:\n"
        + "\n".join(f"- {t}" for t in existing_titles[:60])
        + "\n"
        + growth_section
        + "Return strict JSON: {\"shorts\": [{\"slug\": \"short-...\", \"title\": \"... #Shorts\", "
        "\"hook\": \"2-3 UPPERCASE WORDS\", \"concept\": \"1 sentence citing a real psychology phenomenon\"}]}"
    )
    res = _call_gemini_json(prompt, api_key)
    if not res or not isinstance(res.get("shorts"), list):
        return
    added = 0
    for item in res["shorts"]:
        if not isinstance(item, dict):
            continue
        slug = re.sub(r"[^a-z0-9-]+", "-", str(item.get("slug") or "").lower()).strip("-")
        if not slug or slug in existing_slugs:
            continue
        if str(item.get("title") or "").strip().lower() in {t.lower() for t in existing_titles}:
            continue
        if not slug.startswith("short-"):
            slug = f"short-{slug}"
        shorts.append({
            "slug": slug,
            "title": str(item.get("title") or slug.replace("-", " ").title() + " #Shorts").strip(),
            "hook": ct.derive_hook_words(str(item.get("title") or ""), str(item.get("hook") or "")),
            "concept": str(item.get("concept") or "").strip(),
            "status": "pending",
        })
        existing_slugs.add(slug)
        added += 1
    if added:
        data["shorts"] = shorts
        queue_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[shorts_factory] Auto-refilled {added} new standalone Shorts into {queue_path.name}", flush=True)


def generate_short_script(
    *,
    title: str,
    concept: str,
    mode: str,
    full_video_url: str = "",
) -> dict[str, Any]:
    """Generate a punchy 6-beat (35-48s, ~95 words) vertical Short script + SEO metadata."""
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    cta_rule = (
        "End beat 6 with a punchy, natural audience interaction: invite viewers to tap the full video link in the description or pinned comment, "
        "drop their answer to a quick topic-specific question in the comments, and subscribe to The Curiosity Catalogue."
        if mode == "teaser" and full_video_url
        else "End beat 6 with a punchy, natural audience interaction (<=18 words): ask one specific, relatable question tied to this exact topic "
        "for the comments AND include a quick like/subscribe nudge (e.g., 'Ever catch yourself doing this? Tell me in the comments and subscribe for daily brain glitches.'). "
        "Never use cheesy clichés like 'smash that like button'."
    )
    prompt = (
        f"Write a high-retention 40-second YouTube Short script (85-115 words total, 6 short spoken beats) "
        f"for 'The Curiosity Catalogue'.\n"
        f"Title: {title}\nConcept: {concept}\nMode: {mode}\n"
        "Voice style: warm, intimate, conversational human storyteller (like a smart friend at a coffee shop). "
        "Use natural rhythm, short punchy sentences, and 1 rhetorical question ('But why?'). "
        "Never claim to be a therapist or doctor. "
        "Retention structure: beat 1 (<=12 words) is a visceral cold-open moment or startling claim — NEVER 'have you ever', "
        "'ever wondered', 'picture this' or 'did you know'; beats 2-4 open a curiosity loop and pay it off by beat 5; "
        "the final beat echoes the exact opening hook phrase so the Short loops seamlessly on rewatch. "
        "Vary sentence lengths (burstiness): mix 3-5 word punches with one 15-20 word setup line. "
        f"{cta_rule}\n"
        "Also optimize YouTube Shorts SEO & discovery metadata:\n"
        "- seo_title: <=60 chars punchy curiosity-gap title front-loading the searchable hook, ending with #Shorts\n"
        "- description: Hook-first 2-3 natural sentences answering what viewers search for + 4-5 relevant hashtags (#Shorts + topic hashtags)\n"
        "- tags: array of 10-14 unique topic-specific search phrases (e.g. phenomenon name, 'why do we...', psychology terms)\n"
        "- pinned_comment: specific debate/relatability question tied to this exact topic to spark replies\n"
        "Return strict JSON:\n"
        "{\"seo_title\": \"... #Shorts\", \"hook_overlay\": \"2-3 UPPERCASE WORDS\", "
        "\"beats\": [{\"text\": \"spoken line\", \"overlay\": \"2-4 WORDS\", \"expression\": \"shocked|stressed|curious\", "
        "\"prompt\": \"concrete visual scene: place, character action, key prop\", \"action\": \"full-body action e.g. clutching head, stepping back\", \"prop\": \"key prop or none\"}], "
        "\"description\": \"...\", \"tags\": [\"Shorts\", \"...\"], \"pinned_comment\": \"...\"}"
    )
    parsed = _call_gemini_json(prompt, api_key)
    if parsed and isinstance(parsed.get("beats"), list) and len(parsed["beats"]) >= 4:
        parsed["beats"] = _normalize_short_beats(parsed["beats"])
        return parsed

    hook = ct.derive_hook_words(title, max_words=3)
    if mode == "teaser" and full_video_url:
        beats = [
            {"text": f"Ever noticed how {title.lower().replace('#shorts', '').strip()} happens almost on autopilot?", "overlay": hook, "expression": "shocked"},
            {"text": "Most people think it is just a random quirk or a lack of willpower.", "overlay": "NOT WILLPOWER", "expression": "stressed"},
            {"text": "But why does your brain keep repeating this exact pattern?", "overlay": "BUT WHY?", "expression": "curious"},
            {"text": f"Psychologists found a hidden mechanism behind it: {concept[:110].rstrip('.')}.", "overlay": "THE MECHANISM", "expression": "shocked"},
            {"text": "Once you spot the trigger in real time, you can interrupt the loop in seconds.", "overlay": "BREAK THE LOOP", "expression": "curious"},
            {"text": "Watch the full breakdown via the link below—tell me in the comments if this hits home, and subscribe for more.", "overlay": "WATCH FULL VIDEO", "expression": "curious"},
        ]
        desc = (
            f"Watch the full breakdown here: {full_video_url}\n\n"
            f"{concept}\n\n"
            "Educational psychology content for curiosity and self-reflection (not medical or clinical advice).\n"
            "#Shorts #Psychology #TheCuriosityCatalogue"
        )
        pinned = f"Watch the full episode here -> {full_video_url} — which part hit closest to home?"
    else:
        beats = [
            {"text": "Here is a strange quirk your brain pulls off every single week.", "overlay": hook, "expression": "shocked"},
            {"text": f"{concept[:125].rstrip('.')}.", "overlay": "THE SCIENCE", "expression": "curious"},
            {"text": "Wait—why would your mind even wire itself that way?", "overlay": "WAIT... WHY?", "expression": "shocked"},
            {"text": "Because your brain is built to save energy and predict social threats, not to be 100 percent objective.", "overlay": "ENERGY SAVER", "expression": "stressed"},
            {"text": "The moment you name the bias out loud, its grip on your mood drops noticeably.", "overlay": "NAME IT", "expression": "curious"},
            {"text": "Ever caught your brain doing this? Drop it in the comments, tap like, and subscribe for daily brain glitches.", "overlay": "HAPPENED TO YOU?", "expression": "curious"},
        ]
        desc = (
            f"{concept}\n\n"
            "Subscribe to The Curiosity Catalogue for daily 60-second psychology breakdowns.\n"
            "Educational content only (not medical or clinical advice).\n"
            "#Shorts #Psychology #BrainFacts #TheCuriosityCatalogue"
        )
        pinned = "Have you ever caught your own brain doing this? Tell me in the comments."

    return {
        "hook_overlay": hook,
        "beats": _normalize_short_beats(beats),
        "description": desc,
        "pinned_comment": pinned,
    }


def _build_short_seo_metadata(
    *,
    raw_title: str,
    concept: str,
    mode: str,
    full_video_url: str,
    script: dict[str, Any],
) -> tuple[str, str, list[str], str]:
    """Build unique, high-CTR, search-indexed Shorts title, description, tags, and pinned comment."""
    cand_title = str(script.get("seo_title") or raw_title).strip()
    cand_title = re.sub(r"\s+", " ", cand_title)
    if "#shorts" not in cand_title.lower():
        cand_title = f"{cand_title[:88].rstrip()} #Shorts"
    if len(cand_title) > 100:
        cand_title = cand_title[:92].rstrip() + " #Shorts"

    stop = {"why", "you", "your", "the", "a", "an", "in", "on", "of", "to", "for", "at", "and", "or", "is", "are", "shorts", "with", "that", "this", "into", "from"}
    kw_tokens = [w.lower() for w in re.findall(r"[A-Za-z][A-Za-z0-9']{2,}", f"{raw_title} {concept}") if w.lower() not in stop]
    unique_kw: list[str] = []
    for k in kw_tokens:
        if k not in unique_kw:
            unique_kw.append(k)

    topic_hashtags = [f"#{w.capitalize()}" for w in unique_kw[:2]]
    hashtags = ["#Shorts", "#Psychology", *topic_hashtags, "#HumanBehavior"]
    seen_ht: set[str] = set()
    clean_hashtags = []
    for h in hashtags:
        if h.lower() not in seen_ht:
            clean_hashtags.append(h)
            seen_ht.add(h.lower())
    hashtag_line = " ".join(clean_hashtags[:5])

    base_desc = str(script.get("description") or "").strip()
    base_desc = re.sub(r"(?:#[A-Za-z0-9_]+\s*)+$", "", base_desc).strip()
    parts: list[str] = []
    if mode == "teaser" and full_video_url:
        if full_video_url not in base_desc:
            parts.append(f"Watch the full episode here: {full_video_url}")
    if base_desc:
        parts.append(base_desc)
    else:
        parts.append(concept.strip())
    if "not medical" not in base_desc.lower():
        parts.append("Educational psychology for curiosity and self-reflection (not medical or clinical advice).")
    parts.append(hashtag_line)
    final_desc = "\n\n".join(parts)

    raw_tags: list[str] = []
    if isinstance(script.get("tags"), list):
        raw_tags.extend(str(t).strip() for t in script["tags"] if str(t).strip())
    clean_title_phrase = re.sub(r"#shorts", "", raw_title, flags=re.I).strip(" -:?!")
    fallback_tags = [
        "Shorts",
        "YouTube Shorts",
        clean_title_phrase[:50],
        f"{unique_kw[0]} psychology" if unique_kw else "psychology facts",
        f"{unique_kw[0]} {unique_kw[1]}" if len(unique_kw) >= 2 else "brain psychology",
        "psychology facts",
        "human behavior",
        "cognitive psychology",
        "mind tricks",
        "brain science",
        "self awareness",
        "The Curiosity Catalogue",
    ]
    raw_tags.extend(fallback_tags)
    final_tags: list[str] = []
    seen_t: set[str] = set()
    total_chars = 0
    for t in raw_tags:
        clean_t = re.sub(r"[#,]", "", t).strip()
        if not clean_t or clean_t.lower() in seen_t:
            continue
        if total_chars + len(clean_t) + 2 > 450:
            break
        final_tags.append(clean_t)
        seen_t.add(clean_t.lower())
        total_chars += len(clean_t) + 2
        if len(final_tags) >= 14:
            break

    pinned = str(script.get("pinned_comment") or "").strip()
    if mode == "teaser" and full_video_url and full_video_url not in pinned:
        pinned = f"Watch the full breakdown here -> {full_video_url} — {pinned or 'which part surprised you most?'}"
    elif not pinned:
        pinned = f"Have you ever noticed {clean_title_phrase.lower()} happening to you? Tell me below."

    return cand_title, final_desc, final_tags, pinned


def _synthesize_short_audio_cpu(
    beats: list[dict[str, Any]],
    out_wav: Path,
    dry_run: bool = False,
) -> list[dict[str, Any]]:
    """Synthesize expressive Short narration on 100% CPU (Chatterbox-Turbo + voice_prosody -> edge-tts)."""
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    timings: list[dict[str, Any]] = []

    if dry_run:
        cursor = 0.0
        for idx, b in enumerate(beats, start=1):
            txt = str(b.get("text") or "").strip()
            dur = max(2.4, round(len(txt.split()) * 0.36, 3))
            timings.append({"scene_id": idx, "text": txt, "start_sec": round(cursor, 3), "end_sec": round(cursor + dur, 3), "duration_sec": dur})
            cursor += dur
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "anullsrc=r=24000:cl=mono", "-t", f"{cursor:.2f}", "-c:a", "pcm_s16le", str(out_wav)],
            check=True,
        )
        return timings

    worker_dir = BASE_DIR / "kaggle_worker"
    if str(worker_dir) not in sys.path:
        sys.path.append(str(worker_dir))

    # Primary: delegate to the long-form worker TTS so Shorts inherit its
    # Qwen3-TTS opt-in path (TTS_ENGINE=qwen3_tts), Chatterbox-Turbo guards,
    # duration-drift retries, and warm commercial master in one place.
    # The beat `expression` becomes a supported emotion tag (worker converts
    # tags to prosody marks for Chatterbox and strips them for captions).
    try:
        import worker as kw  # type: ignore

        scenes: list[dict[str, Any]] = []
        for idx, b in enumerate(beats, start=1):
            txt = str(b.get("text") or "").strip()
            tag = _EXPRESSION_TAGS.get(str(b.get("expression") or "").strip().lower(), "")
            scenes.append({
                "scene_id": idx,
                "narration_text": f"{tag} {txt}".strip() if tag else txt,
                "visual_label": str(b.get("overlay") or "").strip(),
                "prompt": str(b.get("prompt") or "").strip(),
                "expression": str(b.get("expression") or "").strip(),
            })
        timings_out = out_wav.parent / f"{out_wav.stem}_line_timings.json"
        kw.synthesize_audio_chatterbox_cpu(scenes, out_wav, input_dir=BASE_DIR, timings_out=timings_out)
        return json.loads(timings_out.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        print(f"[shorts_factory] Worker TTS path failed ({exc}); trying local Chatterbox path", file=sys.stderr, flush=True)

    try:
        import soundfile as sf  # type: ignore
        import torch  # type: ignore
        import voice_prosody as vp  # type: ignore

        try:
            from chatterbox.tts_turbo import ChatterboxTurboTTS  # type: ignore
            model = ChatterboxTurboTTS.from_pretrained(device="cpu")
        except Exception:
            from chatterbox.tts import ChatterboxTTS  # type: ignore
            model = ChatterboxTTS.from_pretrained(device="cpu")

        voice_ref = None
        for cand in (BASE_DIR / "assets" / "voice_ref.wav", BASE_DIR / "voice_ref.wav"):
            if cand.exists() and cand.stat().st_size > 1024:
                voice_ref = str(cand)
                break

        prepared_conds = vp.prepare_chatterbox_voice_ref_float32(model, voice_ref)
        sr = int(getattr(model, "sr", 24000))
        seg_dir = out_wav.parent / "cb_segs"
        seg_dir.mkdir(parents=True, exist_ok=True)
        concat_files: list[Path] = []
        cursor = 0.0
        for idx, b in enumerate(beats, start=1):
            txt = str(b.get("text") or "").strip()
            prosody_cfg, pause_sec = vp.infer_beat_prosody(txt, idx, len(beats))
            kwargs = vp.filter_supported_kwargs(
                model,
                prosody_cfg,
                voice_ref=None if prepared_conds else voice_ref,
            )
            shaped = vp.shape_conversational_text(txt)
            word_cnt = max(1, len(txt.split()))
            max_ok_sec = max(4.8, word_cnt * 0.72 + 1.2)
            min_ok_sec = max(0.6, word_cnt * 0.16)
            wav_cpu = None
            for attempt in range(3):
                attempt_kwargs = dict(kwargs)
                if attempt > 0 and "temperature" in attempt_kwargs:
                    attempt_kwargs["temperature"] = max(0.35, float(attempt_kwargs["temperature"]) - 0.12 * attempt)
                with torch.inference_mode():
                    wav_t = model.generate(shaped, **attempt_kwargs)
                if wav_t.dim() == 1:
                    wav_t = wav_t.unsqueeze(0)
                cand_cpu = wav_t.detach().cpu().float()
                cand_dur = cand_cpu.shape[1] / float(sr)
                wav_cpu = cand_cpu
                if min_ok_sec <= cand_dur <= max_ok_sec:
                    break
                print(
                    f"[shorts_factory] TTS retry {attempt + 1}/2 on beat {idx}: {cand_dur:.2f}s out of bounds "
                    f"[{min_ok_sec:.1f}s..{max_ok_sec:.1f}s] for {word_cnt} words",
                    flush=True,
                )
            short_pause = min(0.14, max(0.08, pause_sec * 0.45))
            padded = torch.cat([wav_cpu, torch.zeros((wav_cpu.shape[0], int(sr * short_pause)))], dim=1)
            seg_p = seg_dir / f"b_{idx:02d}.wav"
            sf.write(str(seg_p), padded.numpy().T, sr)
            dur = max(1.4, padded.shape[1] / float(sr))
            timings.append({"scene_id": idx, "text": txt, "start_sec": round(cursor, 3), "end_sec": round(cursor + dur, 3), "duration_sec": round(dur, 3)})
            cursor += dur
            concat_files.append(seg_p)

        concat_txt = seg_dir / "concat.txt"
        concat_txt.write_text("\n".join(f"file '{p.resolve().as_posix()}'" for p in concat_files) + "\n", encoding="utf-8")
        raw_wav = out_wav.parent / "raw_short.wav"
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(concat_txt), "-ar", str(sr), "-ac", "1", "-c:a", "pcm_s16le", str(raw_wav)], check=True)
        vp.apply_warm_commercial_master(raw_wav, out_wav, sample_rate=sr)
        return timings
    except Exception as exc:
        print(f"[shorts_factory] Chatterbox unavailable ({exc}); trying edge-tts CPU fallback", file=sys.stderr, flush=True)

    try:
        import asyncio
        import edge_tts  # type: ignore

        seg_dir = out_wav.parent / "edge_segs"
        seg_dir.mkdir(parents=True, exist_ok=True)
        concat_paths: list[Path] = []
        cursor = 0.0
        for idx, b in enumerate(beats, start=1):
            txt = str(b.get("text") or "").strip()
            mp3_p = seg_dir / f"b_{idx:02d}.mp3"
            wav_p = seg_dir / f"b_{idx:02d}.wav"

            async def _gen(t: str = txt, p: Path = mp3_p) -> None:
                comm = edge_tts.Communicate(t, "en-US-AndrewNeural", rate="+3%")
                await comm.save(str(p))

            asyncio.run(_gen())
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(mp3_p), "-ar", "24000", "-ac", "1", "-c:a", "pcm_s16le", str(wav_p)], check=True)
            probe = subprocess.run(
                ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(wav_p)],
                capture_output=True, text=True, check=True,
            )
            dur = max(1.5, float(probe.stdout.strip() or "3.0"))
            timings.append({"scene_id": idx, "text": txt, "start_sec": round(cursor, 3), "end_sec": round(cursor + dur, 3), "duration_sec": round(dur, 3)})
            cursor += dur
            concat_paths.append(wav_p)

        concat_txt = seg_dir / "concat.txt"
        concat_txt.write_text("\n".join(f"file '{p.resolve().as_posix()}'" for p in concat_paths) + "\n", encoding="utf-8")
        af = (
            "highpass=f=75,"
            "equalizer=f=185:t=q:w=1.1:g=2.4,"
            "equalizer=f=420:t=q:w=1.4:g=-1.5,"
            "equalizer=f=3400:t=q:w=1.2:g=2.6,"
            "equalizer=f=6800:t=q:w=1.8:g=-1.8,"
            "treble=g=1.4:f=10500,"
            "acompressor=threshold=-20dB:ratio=2.8:attack=6:release=95:makeup=2.5,"
            "loudnorm=I=-14:TP=-1.0:LRA=7"
        )
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(concat_txt), "-af", af, "-ar", "24000", "-ac", "1", "-c:a", "pcm_s16le", str(out_wav)],
            check=True,
        )
        return timings
    except Exception as exc:
        raise RuntimeError(f"All TTS engines (Chatterbox-Turbo and edge-tts) failed: {exc}") from exc


def _fmt_ass_ts(sec: float) -> str:
    cs_total = max(0, int(round(sec * 100)))
    h = cs_total // 360000
    m = (cs_total % 360000) // 6000
    s = (cs_total % 6000) // 100
    cs = cs_total % 100
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _write_shorts_captions_ass(timings: list[dict[str, Any]], ass_path: Path) -> Path:
    """Write punchy 3-4 word chunked Hormozi-style ASS captions placed safely above Shorts UI."""
    header = (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        f"PlayResX: {SHORT_W}\n"
        f"PlayResY: {SHORT_H}\n"
        "ScaledBorderAndShadow: yes\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding\n"
        "Style: ShortPop,DejaVu Sans,68,&H0000E6FF,&H00FFFFFF,&H00101216,&H80000000,"
        "-1,0,0,0,100,100,0,0,1,6,3,2,70,170,470,1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )
    events: list[str] = []
    for item in timings:
        words = str(item.get("text") or "").strip().split()
        if not words:
            continue
        start = float(item["start_sec"])
        end = float(item["end_sec"])
        dur = max(0.5, end - start)
        chunks = [" ".join(words[i : i + 4]) for i in range(0, len(words), 4)]
        step = dur / len(chunks)
        for ci, chunk in enumerate(chunks):
            c_start = start + ci * step
            c_end = start + (ci + 1) * step
            safe = chunk.replace("{", "").replace("}", "").upper()
            events.append(f"Dialogue: 0,{_fmt_ass_ts(c_start)},{_fmt_ass_ts(c_end)},ShortPop,,0,0,0,,{safe}")
    ass_path.write_text(header + "\n".join(events) + "\n", encoding="utf-8")
    return ass_path


def _fmt_srt_ts(sec: float) -> str:
    ms_total = max(0, int(round(float(sec) * 1000)))
    h, rem = divmod(ms_total, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _write_plan_srt(plan: list[dict[str, Any]], srt_path: Path) -> Path:
    """Write an SRT caption track from director-plan caption chunks (for upload_youtube --captions)."""
    cues: list[tuple[float, float, str]] = []
    for item in plan or []:
        for cap in item.get("captions") or []:
            text = str(cap.get("text") or "").strip()
            if text:
                cues.append((float(cap.get("start") or 0.0), float(cap.get("end") or 0.0), text))
    cues.sort()
    blocks = [
        f"{i}\n{_fmt_srt_ts(start)} --> {_fmt_srt_ts(end)}\n{text}"
        for i, (start, end, text) in enumerate(cues, start=1)
    ]
    srt_path.write_text("\n\n".join(blocks) + "\n", encoding="utf-8")
    return srt_path


def _word_align_plan_captions(plan: list[dict[str, Any]], audio_wav: Path) -> int:
    """Replace evenly-split plan captions with faster-whisper word-timestamp chunks.

    Returns number of chunks applied; 0 (and plan unchanged) on any failure so
    the even-split captions remain the safe fallback (long-form parity).
    """
    try:
        import generate_captions as gc  # noqa: PLC0415

        words = gc.transcribe_word_timestamps(audio_wav)
        if not words:
            return 0
        chunks = gc.group_words_into_chunks(words, max_words=3)
        if not chunks:
            return 0
    except Exception as exc:  # noqa: BLE001
        print(f"[shorts_factory] Word-aligned captions skipped ({exc}); keeping plan captions", flush=True)
        return 0

    applied = 0
    timed: list[list[dict[str, Any]]] = [[] for _ in plan]
    starts = [float(p.get("start") or 0.0) for p in plan]
    for chunk in chunks:
        if not chunk:
            continue
        mid = (float(chunk[0].start) + float(chunk[-1].end)) / 2.0
        best_idx = 0
        for idx, item in enumerate(plan):
            if float(item.get("start") or 0.0) <= mid < float(item.get("end") or 0.0):
                best_idx = idx
                break
            if starts[idx] <= mid:
                best_idx = idx
        timed[best_idx].append({
            "text": " ".join(w.word for w in chunk),
            "start": round(float(chunk[0].start), 3),
            "end": round(float(chunk[-1].end), 3),
        })
        applied += 1
    for idx, caps in enumerate(timed):
        if caps:
            plan[idx]["captions"] = caps
    return applied


def _render_vertical_short_mp4(
    *,
    slug: str,
    beats: list[dict[str, Any]],
    timings: list[dict[str, Any]],
    audio_wav: Path,
    out_mp4: Path,
    cta_badge: str,
    hook_title: str = "",
    dry_run: bool = False,
) -> Path:
    """Render a 1080x1920 animated vertical Short using worker.py's Playwright HTML/SVG engine + pop SFX + music."""
    work_dir = out_mp4.parent / f"_{slug}_frames"
    work_dir.mkdir(parents=True, exist_ok=True)

    # Primary: use worker.py's full Playwright animated HTML/SVG scene engine (same visual quality as long-form)
    worker_dir = BASE_DIR / "kaggle_worker"
    if str(worker_dir) not in sys.path:
        sys.path.append(str(worker_dir))
    use_playwright = False
    if not dry_run:
        try:
            import playwright  # type: ignore  # noqa: F401
            import worker as kw  # type: ignore
            use_playwright = hasattr(kw, "render_playwright_short_video")
        except Exception as exc:
            raise RuntimeError(
                f"Playwright is required to render animated Shorts matching long-form quality ({exc}). "
                "Install playwright + chromium in .render_venv."
            ) from exc

    if use_playwright:
        import worker as kw  # type: ignore

        scenes = []
        for idx, (b, tinfo) in enumerate(zip(beats, timings), start=1):
            scenes.append({
                "scene_id": idx,
                "narration_text": str(b.get("text") or tinfo.get("text") or "").strip(),
                "visual_label": str(b.get("overlay") or "").strip(),
                "prompt": str(b.get("prompt") or b.get("visual") or "").strip(),
                "action": str(b.get("action") or "").strip(),
                "prop": str(b.get("prop") or "").strip(),
                "expression": str(b.get("expression") or "").strip(),
                "duration_sec": float(tinfo.get("duration_sec") or 3.0),
            })
        total_dur = max(2.0, sum(float(t.get("duration_sec") or 3.0) for t in timings))
        plan = kw.build_director_plan(scenes, timings, caption_max_words=3)
        # Word-aligned captions (faster-whisper) replace the even-split chunks when available.
        if _word_align_plan_captions(plan, audio_wav):
            print("[shorts_factory] Applied word-aligned captions to director plan", flush=True)
        # Persist plan + SRT beside the MP4 for QA (acting gate) and the upload caption track.
        try:
            (out_mp4.parent / f"{slug}_director_plan.json").write_text(
                json.dumps(plan, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8"
            )
            _write_plan_srt(plan, out_mp4.parent / f"{slug}_captions.srt")
            kw.write_captions_ass(plan, out_mp4.parent / f"{slug}_captions.ass")
        except Exception as exc:  # noqa: BLE001
            print(f"[shorts_factory] Warning: could not persist director plan/SRT ({exc})", flush=True)
        video_only = work_dir / f"{slug}_video_only.mp4"
        kw.render_playwright_short_video(
            plan,
            total_dur,
            work_dir,
            video_only,
            hook_title=hook_title,
            cta_badge=cta_badge,
            dry_run=False,
        )
        sfx_wav = work_dir / f"{slug}_sfx.wav"
        kw.generate_procedural_pop_sfx(plan, total_dur, sfx_wav)
        kw.mix_and_mux_final(
            video_only,
            audio_wav,
            sfx_wav,
            BASE_DIR,
            out_mp4,
            dry_run=False,
        )
        shutil.rmtree(work_dir, ignore_errors=True)
        return out_mp4
    base_pal = ct._stable_index(slug, "short_pal", len(ct.PALETTES))

    seg_videos: list[Path] = []
    for idx, (beat, tinfo) in enumerate(zip(beats, timings), start=1):
        overlay = ct.derive_hook_words(str(beat.get("overlay") or beat.get("text") or ""), str(beat.get("overlay") or ""), max_words=3)
        metaphor, inf_expr = ct.infer_metaphor_and_expression(str(beat.get("text") or ""))
        expr = str(beat.get("expression") or inf_expr)
        cfg = ct.CpuThumbConfig(
            slug=f"{slug}_b{idx}",
            hook=overlay,
            palette_idx=(base_pal + (idx // 2)) % len(ct.PALETTES),
            expression=expr,
            metaphor=metaphor,
            cta_badge=cta_badge if idx == len(beats) else "",
        )
        card_png = work_dir / f"beat_{idx:02d}.png"
        ct.render_short_cover(cfg, card_png)

        dur = max(1.5, float(tinfo["duration_sec"]))
        n_frames = max(30, int(round(dur * SHORT_FPS)))
        seg_mp4 = work_dir / f"beat_{idx:02d}.mp4"
        zp = f"zoompan=z='min(zoom+0.0006,1.07)':d={n_frames}:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s={SHORT_W}x{SHORT_H}:fps={SHORT_FPS}"
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error",
                "-loop", "1", "-i", str(card_png),
                "-vf", f"{zp},format=yuv420p",
                "-t", f"{dur:.3f}",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-r", str(SHORT_FPS),
                str(seg_mp4),
            ],
            check=True,
        )
        seg_videos.append(seg_mp4)

    concat_txt = work_dir / "vconcat.txt"
    concat_txt.write_text("\n".join(f"file '{p.resolve().as_posix()}'" for p in seg_videos) + "\n", encoding="utf-8")
    raw_vid = work_dir / "raw_vertical.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(concat_txt), "-c", "copy", str(raw_vid)],
        check=True,
    )

    ass_path = _write_shorts_captions_ass(timings, work_dir / "captions.ass")
    ass_escaped = ass_path.resolve().as_posix().replace(":", "\\:")
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-i", str(raw_vid),
            "-i", str(audio_wav),
            "-vf", f"ass='{ass_escaped}'",
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "21", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
            "-shortest", "-movflags", "+faststart",
            str(out_mp4),
        ],
        check=True,
    )
    shutil.rmtree(work_dir, ignore_errors=True)
    return out_mp4


def _maybe_flux_cover_bg(
    *,
    slug: str,
    hook: str,
    concept: str,
    expression: str,
    metaphor: str,
    out_dir: Path,
) -> Path | None:
    """Optional FLUX/Pollinations vertical-cover background (long-form thumbnail parity).

    Only attempted when the same AI-image secrets the long-form workflow uses
    are present; any failure silently falls back to the CPU cover art.
    """
    has_keys = bool(
        (os.environ.get("CLOUDFLARE_ACCOUNT_ID") and os.environ.get("CLOUDFLARE_API_TOKEN"))
        or os.environ.get("POLLINATIONS_API_KEY")
    )
    if not has_keys:
        return None
    try:
        import thumbnail_builder as tb  # noqa: PLC0415

        spec = tb.ThumbnailSpec(
            label="SHORT",
            headline=hook,
            scene_prompt=f"{concept} — centered subject, vertical composition with safe center crop",
            expression=expression or "shocked",
            metaphor=metaphor or "brain",
        )
        bg_path = out_dir / f"{slug}_cover_bg.png"
        tb.generate_thumbnail_background(
            spec,
            bg_path,
            provider_name="auto",
            seed=ct._stable_index(slug, "cover_bg", 100000),
            force=False,
        )
        return bg_path if bg_path.exists() and bg_path.stat().st_size > 1024 else None
    except Exception as exc:  # noqa: BLE001
        print(f"[shorts_factory] FLUX cover background skipped ({exc}); using CPU cover", flush=True)
        return None


def _record_short_attempt(
    queue_path: Path,
    qdata: dict[str, Any],
    all_shorts: list[dict[str, Any]],
    item: dict[str, Any],
    error: str,
) -> None:
    """Persist a failed attempt on a Shorts queue item; quarantine at the cap."""
    if not item:
        return
    try:
        attempts = int(item.get("attempts") or 0) + 1
    except (TypeError, ValueError):
        attempts = 1
    item["attempts"] = attempts
    item["last_error"] = str(error)[:300]
    item["last_attempt_at"] = datetime.now(timezone.utc).isoformat()
    if attempts >= SHORT_MAX_ATTEMPTS and item.get("status", "pending") == "pending":
        item["status"] = "failed"
        item["failed_at"] = item["last_attempt_at"]
    qdata["shorts"] = all_shorts
    try:
        queue_path.write_text(json.dumps(qdata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[shorts_factory] Recorded failed attempt {attempts}/{SHORT_MAX_ATTEMPTS} for '{item.get('slug')}' (status={item.get('status')})", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[shorts_factory] Warning: could not persist attempt for '{item.get('slug')}' ({exc})", flush=True)


def _pick_next_standalone(queue_path: Path) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    data = json.loads(queue_path.read_text(encoding="utf-8"))
    shorts = list(data.get("shorts") or [])
    for item in shorts:
        if item.get("status", "pending") != "pending":
            continue
        try:
            attempts = int(item.get("attempts") or 0)
        except (TypeError, ValueError):
            attempts = 0
        if attempts >= SHORT_MAX_ATTEMPTS:
            item["status"] = "failed"
            item["failed_at"] = datetime.now(timezone.utc).isoformat()
            item["failure_reason"] = f"{attempts} failed attempts (cap {SHORT_MAX_ATTEMPTS})"
            print(f"[shorts_factory] QUARANTINED: '{item.get('slug')}' exceeded {SHORT_MAX_ATTEMPTS} attempts; marked failed.", flush=True)
            continue
        return item, shorts, data
    if not shorts:
        raise RuntimeError(f"No Shorts found in {queue_path}")
    raise RuntimeError(f"No pending Shorts remain in {queue_path} (all done/failed); refill required")


def _load_episode_teaser_context(slug: str) -> str:
    """Real episode material for teaser scripts: hook lines from script.json beats
    (falling back to metadata) so the teaser matches the actual long-form video
    instead of inventing a generic mechanism from the title alone."""
    proj = BASE_DIR / "projects" / slug
    lines: list[str] = []
    try:
        script = json.loads((proj / "script.json").read_text(encoding="utf-8"))
        for beat in (script.get("beats") or [])[:14]:
            text = str(beat.get("text") or "").strip()
            if text:
                lines.append(text)
        if not lines:
            for sent in (script.get("sentences") or [])[:10]:
                text = str(sent.get("text") or "").strip()
                if text:
                    lines.append(text)
    except Exception:
        lines = []
    if not lines:
        try:
            meta = json.loads((proj / "metadata.json").read_text(encoding="utf-8"))
            for key in ("hook", "thumbnail_hook", "description"):
                val = str(meta.get(key) or "").strip()
                if val:
                    lines.append(val)
        except Exception:
            lines = []
    return " ".join(lines)[:900]


def _pick_long_video_for_teaser(topics_path: Path) -> dict[str, str]:
    candidates: list[dict[str, str]] = []
    if topics_path.exists():
        try:
            tdata = json.loads(topics_path.read_text(encoding="utf-8"))
            for item in tdata.get("topics") or []:
                vid = str(item.get("video_id") or "").strip()
                if vid and item.get("status") == "done":
                    candidates.append({
                        "slug": str(item.get("slug") or ""),
                        "title": str(item.get("title") or ""),
                        "video_id": vid,
                        "hook": ct.derive_hook_words(str(item.get("title") or ""), max_words=3),
                    })
        except Exception:
            pass
    if not candidates:
        candidates = list(LIVE_LONG_FALLBACK)
    day_idx = datetime.now(timezone.utc).timetuple().tm_yday
    # Rank by measured views (weekly analytics) when available and rotate only
    # among the proven top performers instead of blind day-of-year rotation.
    views_index = _analytics_views_index()
    if views_index:
        def _views_of(c: dict[str, str]) -> int:
            return max(
                views_index.get(str(c.get("video_id") or "").lower(), 0),
                views_index.get(str(c.get("title") or "").lower(), 0),
            )

        ranked = sorted(candidates, key=_views_of, reverse=True)
        if _views_of(ranked[0]) > 0:
            top = ranked[: min(3, len(ranked))]
            return top[day_idx % len(top)]
    return candidates[day_idx % len(candidates)]


def run_slot(
    *,
    slot: int,
    mode_override: str,
    queue_path: Path,
    topics_path: Path,
    out_dir: Path,
    upload: bool,
    dry_run: bool,
    client_secrets: Path,
    token_path: Path,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    mode = mode_override if mode_override != "auto" else ("teaser" if slot == 2 else "standalone")

    if mode == "standalone":
        auto_refill_shorts_queue(queue_path, min_pending=5)
        item, all_shorts, qdata = _pick_next_standalone(queue_path)
        slug = str(item["slug"])
        title = str(item["title"])
        concept = str(item.get("concept") or title)
        full_url = ""
        explicit_hook = str(item.get("hook") or "")
        cta_badge = "SUBSCRIBE FOR MORE"
    else:
        long_ep = _pick_long_video_for_teaser(topics_path)
        slug = f"teaser-{long_ep['slug']}"
        title = f"{long_ep['title'][:75]} (60-Sec Breakdown) #Shorts"
        episode_context = _load_episode_teaser_context(str(long_ep.get("slug") or ""))
        concept = (
            f"Teaser breakdown of {long_ep['title']}. Faithful to these real episode beats: {episode_context}"
            if episode_context
            else f"Teaser breakdown of {long_ep['title']}"
        )
        full_url = f"https://www.youtube.com/watch?v={long_ep['video_id']}"
        explicit_hook = str(long_ep.get("hook") or "")
        cta_badge = "FULL VIDEO IN DESCRIPTION"
        item, all_shorts, qdata = {}, [], {}

    script = generate_short_script(title=title, concept=concept, mode=mode, full_video_url=full_url)
    # Long-form script_doctor parity (lint + one rewrite pass) and a pre-TTS
    # duration guard so an over-long read fails cheap here, not at QA after render.
    beats = _trim_beats_to_duration(_polish_short_beats(list(script["beats"]), title=title, concept=concept))
    hook_overlay = ct.derive_hook_words(title, explicit_hook or str(script.get("hook_overlay") or ""), max_words=3)

    metaphor, expr = ct.infer_metaphor_and_expression(f"{slug} {title} {concept}")
    cover_cfg = ct.CpuThumbConfig(
        slug=slug,
        hook=hook_overlay,
        palette_idx=ct._stable_index(slug, "cover", len(ct.PALETTES)),
        expression=expr,
        metaphor=metaphor,
        cta_badge=cta_badge,
        bg_path=_maybe_flux_cover_bg(slug=slug, hook=hook_overlay, concept=concept, expression=expr, metaphor=metaphor, out_dir=out_dir),
    )
    cover_png = ct.render_short_cover(cover_cfg, out_dir / f"{slug}_cover.png")

    audio_wav = out_dir / f"{slug}_audio.wav"
    short_mp4 = out_dir / f"{slug}.mp4"
    try:
        timings = _synthesize_short_audio_cpu(beats, audio_wav, dry_run=dry_run)
        _render_vertical_short_mp4(
            slug=slug,
            beats=beats,
            timings=timings,
            audio_wav=audio_wav,
            out_mp4=short_mp4,
            cta_badge=cta_badge,
            hook_title=hook_overlay,
            dry_run=dry_run,
        )
    except Exception as exc:  # noqa: BLE001
        if upload and not dry_run and mode == "standalone" and item:
            _record_short_attempt(queue_path, qdata, all_shorts, item, f"{type(exc).__name__}: {exc}")
        raise

    seo_title, seo_desc, seo_tags, seo_pinned = _build_short_seo_metadata(
        raw_title=title,
        concept=concept,
        mode=mode,
        full_video_url=full_url,
        script=script,
    )
    meta_out = {
        "slug": slug,
        "slot": slot,
        "mode": mode,
        "title": seo_title,
        "hook": hook_overlay,
        "full_video_url": full_url,
        "description": seo_desc,
        "pinned_comment": seo_pinned,
        "video_path": str(short_mp4),
        "cover_path": str(cover_png),
        "duration_sec": round(sum(float(t["duration_sec"]) for t in timings), 2),
        "tags": seo_tags,
    }
    meta_path = out_dir / f"{slug}_meta.json"
    meta_path.write_text(json.dumps(meta_out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Automated Pre-Upload Quality Control Gate (scans final MP4 audio + video + cover)
    import qa_gate as qg

    def _load_plan() -> list[dict[str, Any]]:
        plan_path = out_dir / f"{slug}_director_plan.json"
        try:
            loaded = json.loads(plan_path.read_text(encoding="utf-8"))
            return loaded if isinstance(loaded, list) else []
        except Exception:
            return []

    _captions_ass = out_dir / f"{slug}_captions.ass"
    qc_report = qg.run_short_qa_gate(
        video_path=short_mp4,
        cover_path=cover_png,
        title=meta_out["title"],
        description=meta_out["description"],
        dry_run=dry_run,
        beats=beats,
        scenes=_load_plan(),
        captions_ass_path=_captions_ass if _captions_ass.exists() else None,
    )
    qc_path = out_dir / f"{slug}_qc_report.json"
    qc_path.write_text(json.dumps(qc_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    meta_out["qc_report"] = qc_report
    for chk in qc_report["checks"]:
        mark = "PASS" if chk["passed"] else "FAIL"
        print(f"[SHORT QC {mark}] {chk['check']}: {chk['detail']}", flush=True)
    if not qc_report["passed"]:
        failed = [c["check"] for c in qc_report["checks"] if not c["passed"]]
        print(f"SHORTS QA GATE FAILED ({', '.join(failed)}) — upload cancelled.", file=sys.stderr, flush=True)
        if upload and not dry_run:
            if mode == "standalone" and item:
                _record_short_attempt(queue_path, qdata, all_shorts, item, f"Shorts QC failed: {', '.join(failed)}")
            raise RuntimeError(f"Shorts QC failed ({', '.join(failed)}); YouTube upload cancelled.")

    upload_result: dict[str, Any] | None = None
    if upload and not dry_run:
        cmd = [
            sys.executable,
            str(SCRIPT_DIR / "upload_youtube.py"),
            "--video", str(short_mp4),
            "--thumbnail", str(cover_png),
            "--title", meta_out["title"],
            "--description", meta_out["description"],
            "--tags", ",".join(meta_out["tags"]),
            "--comment", meta_out["pinned_comment"],
            "--post-comment",
            "--privacy", "public",
            "--client-secrets", str(client_secrets),
            "--token", str(token_path),
        ]
        _captions_srt = out_dir / f"{slug}_captions.srt"
        if _captions_srt.exists():
            cmd.extend(["--captions", str(_captions_srt)])
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        print(proc.stdout, flush=True)
        marker = proc.stdout.rfind("\n{")
        raw_j = proc.stdout[marker + 1 :] if marker != -1 else proc.stdout[proc.stdout.find("{") :]
        upload_result = json.loads(raw_j)
        if mode == "standalone" and item:
            item["status"] = "done"
            item["video_id"] = upload_result.get("video_id", "")
            item["published_at"] = datetime.now(timezone.utc).isoformat()
            qdata["shorts"] = all_shorts
            queue_path.write_text(json.dumps(qdata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    meta_out["upload"] = upload_result
    print(json.dumps(meta_out, indent=2), flush=True)
    return meta_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Daily 3 Shorts Factory (2 Standalone + 1 Long-Video Teaser, 100% CPU).")
    parser.add_argument("--slot", type=int, choices=[1, 2, 3], default=1, help="Daily slot: 1=Standalone, 2=Long-Video Teaser, 3=Standalone")
    parser.add_argument("--mode", choices=["auto", "standalone", "teaser"], default="auto")
    parser.add_argument("--queue", type=Path, default=DEFAULT_SHORTS_QUEUE)
    parser.add_argument("--topics", type=Path, default=DEFAULT_TOPICS_FILE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--upload", action="store_true", help="Upload directly to YouTube via upload_youtube.py")
    parser.add_argument("--dry-run", action="store_true", help="Fast smoke test without TTS/YouTube upload")
    parser.add_argument("--client-secrets", type=Path, default=BASE_DIR / "client_secrets.json")
    parser.add_argument("--token", type=Path, default=BASE_DIR / "token.json")
    args = parser.parse_args()

    run_slot(
        slot=args.slot,
        mode_override=args.mode,
        queue_path=args.queue,
        topics_path=args.topics,
        out_dir=args.out_dir,
        upload=args.upload,
        dry_run=args.dry_run,
        client_secrets=args.client_secrets,
        token_path=args.token,
    )


if __name__ == "__main__":
    main()