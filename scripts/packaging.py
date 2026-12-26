#!/usr/bin/env python3
"""Growth & packaging engine driven by `config/growth_spec.json`.

Generates:
  - 3 title variants (< 55 chars: curiosity-gap, contrarian, and "why you...")
  - Clean 2-layer 1280x720 thumbnail spec + Pillow overlay (NO SDXL-rendered text)
  - SEO `metadata.json` / `description.txt` with exact Orpheus TTS auto-chapters,
    5-8 natural long-tail tags, and a pinned-comment question
  - Script retention validation against `script_rules`
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
from typing import Any

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_GROWTH_SPEC_PATH = BASE_DIR / "config" / "growth_spec.json"
DEFAULT_RENDER_SPEC_PATH = BASE_DIR / "config" / "render_spec.json"

# 6 distinct high-contrast Ink Explainer palettes so consecutive thumbnails never look like clones
THUMBNAIL_PALETTES: tuple[tuple[tuple[int, int, int], str], ...] = (
    ((24, 92, 102), "#FFE600"),    # Deep Teal + Electric Yellow
    ((168, 44, 38), "#FFF4D6"),    # Vermilion Ink + Warm Cream
    ((34, 48, 86), "#FFB703"),     # Midnight Indigo + Amber Gold
    ((46, 98, 66), "#FFF75E"),     # Forest Sage + Lemon Pop
    ((96, 46, 104), "#FFDF6B"),    # Plum Ink + Soft Gold
    ((178, 92, 28), "#FFFFFF"),    # Burnt Ochre + Crisp White
)

EDUCATIONAL_DISCLAIMER = (
    "Note: This video explores published psychology and behavioral research "
    "for educational and entertainment purposes and is not medical or clinical advice."
)


def pick_thumbnail_palette(slug: str) -> tuple[tuple[int, int, int], str]:
    """Deterministically pick a distinct Ink Explainer palette per episode slug."""
    digest = int(hashlib.sha256(str(slug or "").encode("utf-8")).hexdigest()[:8], 16)
    return THUMBNAIL_PALETTES[digest % len(THUMBNAIL_PALETTES)]


def load_growth_spec(path: Path = DEFAULT_GROWTH_SPEC_PATH) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_render_spec(path: Path = DEFAULT_RENDER_SPEC_PATH) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _trim_title(text: str, max_chars: int = 55) -> str:
    clean = re.sub(r"\s+", " ", str(text or "")).strip(" -:;,.!?")
    if len(clean) <= max_chars:
        return clean
    return clean[:max_chars].rsplit(" ", 1)[0].rstrip(" -:;,.!?")


def _format_yt_timestamp(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def build_title_variants(topic_title: str, *, max_chars: int = 55) -> dict[str, str]:
    """Generate 3 distinct, natural title variants strictly under max_chars."""
    clean = re.sub(r"\s+", " ", str(topic_title or "")).strip()
    lower = clean.lower()
    limit = max(20, max_chars - 1)
    m = re.match(r"^why\s+you\s+(.+)$", lower)
    if m:
        core_raw = clean[m.start(1):].strip(" ?.!")
    else:
        core_raw = clean.strip(" ?.!")
    core_short = re.sub(r"^(?:suddenly|actually|always|really)\s+", "", core_raw, flags=re.IGNORECASE)

    why_you = _trim_title(clean if lower.startswith("why you") else f"Why You {core_short}", limit)
    curiosity_gap = f"The Odd Reason You {core_short}"
    if len(curiosity_gap) > limit:
        curiosity_gap = f"Why Your Brain Replays {core_short.split('at ', 1)[-1].title()}" if " at " in core_short.lower() else f"The Odd Reason: {core_short}"
    contrarian = f"It's Not Just You: {why_you}"
    if len(contrarian) > limit:
        contrarian = f"Stop Blaming Yourself for {core_short.split('at ', 1)[-1]}" if " at " in core_short.lower() else f"Not Your Fault: {core_short}"
    return {
        "curiosity_gap": _trim_title(curiosity_gap, limit),
        "contrarian": _trim_title(contrarian, limit),
        "why_you": _trim_title(why_you, limit),
    }


def _pick_hook_overlay_text(title_variants: dict[str, str], topic_title: str, preferred: str = "") -> str:
    """Return 2-4 bold uppercase words that COMPLEMENT the title (never repeat it word-for-word)."""
    if preferred and 2 <= len(preferred.split()) <= 4:
        return preferred.strip().upper()
    title_words = set(re.findall(r"[a-z0-9]+", " ".join(title_variants.values()).lower()))
    low = topic_title.lower()
    if "cringe" in low or "memor" in low:
        return "2:14 AM LOOP"
    if "procrastinat" in low:
        return "NOT LAZINESS"
    if "sound" in low or "voice" in low:
        return "BRAIN TRICK"
    if "watched" in low:
        return "FALSE ALARM"
    candidates = [w.upper() for w in re.findall(r"[A-Za-z]+", topic_title) if w.lower() not in title_words]
    if len(candidates) >= 2:
        return " ".join(candidates[:3])
    return "HIDDEN REFLEX"


def build_thumbnail_prompt(
    action: str,
    *,
    growth_spec: dict[str, Any] | None = None,
    render_spec: dict[str, Any] | None = None,
) -> dict[str, str]:
    """Build a text-free, grid-free Layer 1 SDXL-Turbo thumbnail prompt."""
    gs = growth_spec or load_growth_spec()
    rs = render_spec or load_render_spec()
    thumb_cfg = (gs.get("packaging") or {}).get("thumbnail") or {}
    forbidden = list((rs.get("style") or {}).get("forbidden_triggers") or [])
    cleaned = str(action or "").strip()
    cleaned = re.sub(r"#[0-9A-Fa-f]{6}\b", "", cleaned)
    if forbidden:
        pat = re.compile(
            r"\b(?:" + "|".join(re.escape(t) for t in sorted(forbidden, key=len, reverse=True)) + r")\b",
            flags=re.IGNORECASE,
        )
        cleaned = pat.sub("", cleaned)
    cleaned = re.sub(r"\s*,\s*,+", ", ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,.;:")
    if len(cleaned) > 160:
        cleaned = cleaned[:160].rsplit(" ", 1)[0].rstrip(" ,.;:")
    prefix = str(thumb_cfg.get("positive_prefix") or "").strip()
    positive = f"{prefix}, {cleaned}" if cleaned else prefix
    negative = str(thumb_cfg.get("negative_prompt") or "").strip()
    return {"positive_prompt": positive, "negative_prompt": negative}


def render_thumbnail_overlay(
    bg_image_path: Path | None,
    hook_text: str,
    out_png: Path,
    *,
    growth_spec: dict[str, Any] | None = None,
    bg_rgb: tuple[int, int, int] = (24, 92, 102),
    fill_color_override: str | None = None,
) -> Path:
    """Render Layer 2 bold uppercase Pillow overlay onto a 1280x720 PNG outside the timestamp corner."""
    from PIL import Image, ImageDraw, ImageFont

    gs = growth_spec or load_growth_spec()
    thumb_cfg = (gs.get("packaging") or {}).get("thumbnail") or {}
    ov = thumb_cfg.get("overlay") or {}
    width = int(thumb_cfg.get("width") or 1280)
    height = int(thumb_cfg.get("height") or 720)
    safe = ov.get("safe_area") or {}
    x_min = int(safe.get("x_min") or 56)
    y_min = int(safe.get("y_min") or 140)
    max_right = min(int(safe.get("max_text_right") or 980), 1049)
    max_bottom = min(int(safe.get("max_text_bottom") or 590), 619)

    if bg_image_path and bg_image_path.exists():
        img = Image.open(bg_image_path).convert("RGBA").resize((width, height), Image.Resampling.LANCZOS)
    else:
        img = Image.new("RGBA", (width, height), (*bg_rgb, 255))

    draw = ImageDraw.Draw(img)
    text = re.sub(r"\s+", " ", str(hook_text or "")).strip()
    if ov.get("uppercase", True):
        text = text.upper()
    words = text.split()
    lines = [" ".join(words[:2]), " ".join(words[2:4])] if len(words) >= 3 else [text]
    lines = [ln for ln in lines if ln]

    font_path = next((p for p in (ov.get("font_candidates") or []) if Path(p).exists()), None)
    stroke_w = int(ov.get("stroke_width") or 8)
    shadow_dx, shadow_dy = ov.get("shadow_offset") or [6, 6]
    fill_color = str(fill_color_override or ov.get("fill_color") or "#FFE600")
    stroke_color = str(ov.get("stroke_color") or "#000000")
    shadow_color = str(ov.get("shadow_color") or "#000000CC")

    font_size = 118
    font = None
    while font_size >= 48:
        font = ImageFont.truetype(font_path, font_size) if font_path else ImageFont.load_default()
        boxes = [draw.textbbox((0, 0), ln, font=font, stroke_width=stroke_w) for ln in lines]
        max_w = max((b[2] - b[0]) for b in boxes)
        total_h = sum((b[3] - b[1]) for b in boxes) + max(0, len(lines) - 1) * 18
        if x_min + max_w + abs(shadow_dx) <= max_right and y_min + total_h + abs(shadow_dy) <= max_bottom:
            break
        font_size -= 6

    cur_y = y_min
    for ln in lines:
        draw.text((x_min + shadow_dx, cur_y + shadow_dy), ln, font=font, fill=shadow_color, stroke_width=stroke_w, stroke_fill=shadow_color)
        draw.text((x_min, cur_y), ln, font=font, fill=fill_color, stroke_width=stroke_w, stroke_fill=stroke_color)
        bbox = draw.textbbox((x_min, cur_y), ln, font=font, stroke_width=stroke_w)
        cur_y += (bbox[3] - bbox[1]) + 18

    out_png.parent.mkdir(parents=True, exist_ok=True)
    img.convert("RGB").save(out_png, format="PNG")
    return out_png


def build_auto_chapters(
    line_timings: list[dict[str, Any]],
    *,
    chapter_titles: list[str] | None = None,
    chapter_specs: list[dict[str, Any]] | None = None,
    min_gap_sec: float = 45.0,
) -> list[dict[str, Any]]:
    """Build YouTube chapters anchored to exact TTS line timings using chapter `match` phrases when available."""
    if not line_timings:
        return [{"timestamp": "00:00", "start_sec": 0.0, "title": "The Hook"}]
    total_dur = max((float(item.get("end_sec") or item.get("start_sec") or 0.0) for item in line_timings), default=0.0)
    max_chapter_sec = max(0.0, total_dur - 10.0) if total_dur > 20.0 else total_dur
    if chapter_specs:
        matched: list[dict[str, Any]] = []
        last_sec = -10.0
        search_from = 0
        for idx, spec in enumerate(chapter_specs):
            title = str(spec.get("title") or "").strip()
            if not title:
                continue
            if idx == 0:
                matched.append({"timestamp": "00:00", "start_sec": 0.0, "title": title})
                last_sec = 0.0
                continue
            needle = re.sub(r"[^a-z0-9 ]+", " ", str(spec.get("match") or "").lower()).strip()
            needle_words = [w for w in needle.split() if len(w) >= 3]
            found_sec: float | None = None
            if needle:
                for li in range(search_from, len(line_timings)):
                    hay = re.sub(r"[^a-z0-9 ]+", " ", str(line_timings[li].get("text") or "").lower())
                    if needle in hay or (len(needle_words) >= 3 and sum(1 for w in needle_words if w in hay) >= max(3, int(len(needle_words) * 0.75))):
                        cand_s = float(line_timings[li].get("start_sec") or 0.0)
                        if cand_s - last_sec >= 12.0 and (max_chapter_sec <= 0 or cand_s <= max_chapter_sec):
                            found_sec = cand_s
                            search_from = li + 1
                            break
            if found_sec is not None:
                matched.append({"timestamp": _format_yt_timestamp(found_sec), "start_sec": round(found_sec, 2), "title": title})
                last_sec = found_sec
        if len(matched) >= 3:
            return matched
    default_names = chapter_titles or [
        "The Hook",
        "Why It Happens",
        "What Your Brain Is Doing",
        "The Hidden Pattern",
        "How to Reset It",
    ]
    chapters: list[dict[str, Any]] = [{"timestamp": "00:00", "start_sec": 0.0, "title": default_names[0]}]
    last_sec = 0.0
    name_idx = 1
    for item in line_timings:
        s = float(item.get("start_sec") or 0.0)
        if max_chapter_sec > 0 and s > max_chapter_sec:
            break
        if s - last_sec >= min_gap_sec and name_idx < len(default_names):
            chapters.append({"timestamp": _format_yt_timestamp(s), "start_sec": round(s, 2), "title": default_names[name_idx]})
            last_sec = s
            name_idx += 1
    return chapters


def validate_script_retention(
    script_data: dict[str, Any],
    *,
    growth_spec: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate script against retention & hook rules in config/growth_spec.json."""
    gs = growth_spec or load_growth_spec()
    rules = gs.get("script_rules") or {}
    sentences = [str(s.get("text") or "").strip() for s in (script_data.get("sentences") or []) if s.get("text")]
    issues: list[str] = []

    if sentences:
        intro_low = sentences[0].lower()
        for phrase in rules.get("banned_intros") or []:
            if phrase.lower() in intro_low:
                issues.append(f"Banned intro phrase detected: '{phrase}'")
        outro_low = sentences[-1].lower()
        for phrase in rules.get("banned_outros") or []:
            if phrase.lower() in outro_low:
                issues.append(f"Banned outro phrase detected: '{phrase}'")
        q_count = sum(1 for s in sentences if "?" in s)
        est_minutes = max(1.0, sum(len(s.split()) for s in sentences) / 150.0)
        min_loops = max(1, int(est_minutes / 1.5))
        if q_count < min_loops:
            issues.append(f"Open-loop question count ({q_count}) below target ({min_loops} for ~{est_minutes:.1f}m)")
    else:
        issues.append("Script has no narration sentences.")

    return {"passed": not issues, "issues": issues, "sentence_count": len(sentences)}



def _load_recent_live_videos(exclude_slug: str, limit: int = 3) -> list[dict[str, str]]:
    """Return up to `limit` already-published long-form videos from topics.json for binge-loop links."""
    topics_file = BASE_DIR / "topics.json"
    if not topics_file.exists():
        return []
    try:
        data = json.loads(topics_file.read_text(encoding="utf-8"))
    except Exception:
        return []
    items = data.get("topics", data) if isinstance(data, dict) else data
    if not isinstance(items, list):
        return []
    live: list[dict[str, str]] = []
    for item in reversed(items):
        if not isinstance(item, dict):
            continue
        if item.get("status") != "done":
            continue
        slug = str(item.get("slug") or "").strip()
        vid = str(item.get("video_id") or "").strip()
        title = str(item.get("title") or "").strip()
        if not vid or not title or slug == exclude_slug:
            continue
        live.append({"slug": slug, "title": title, "url": f"https://youtu.be/{vid}"})
        if len(live) >= limit:
            break
    return live

def build_packaging_bundle(
    *,
    slug: str,
    topic_title: str,
    primary_keyword: str,
    hook_line: str,
    thumbnail_action: str,
    line_timings: list[dict[str, Any]],
    out_dir: Path,
    tags: list[str] | None = None,
    pinned_comment: str | None = None,
    preferred_overlay_text: str = "",
    render_thumb_bg: Path | None = None,
    growth_spec: dict[str, Any] | None = None,
    render_spec: dict[str, Any] | None = None,
    project_metadata: dict[str, Any] | None = None,
) -> dict[str, Path]:
    """Write packaging.json, metadata.json, description.txt, and thumbnail_1280x720.png."""
    gs = growth_spec or load_growth_spec()
    rs = render_spec or load_render_spec()
    pmeta = project_metadata if isinstance(project_metadata, dict) else {}
    out_dir.mkdir(parents=True, exist_ok=True)

    max_title = int((gs.get("packaging") or {}).get("max_title_chars") or 55)
    effective_title = str(pmeta.get("title") or topic_title).strip()
    titles = build_title_variants(effective_title, max_chars=max_title)
    pref_overlay = preferred_overlay_text or str(pmeta.get("thumbnail_hook") or "").strip()
    overlay_text = _pick_hook_overlay_text(titles, effective_title, pref_overlay)
    thumb_prompts = build_thumbnail_prompt(thumbnail_action, growth_spec=gs, render_spec=rs)

    # Preserve episode-specific chapter titles from projects/<slug>/metadata.json to avoid YPP boilerplate
    raw_proj_chapters = pmeta.get("chapters") if isinstance(pmeta.get("chapters"), list) else []
    proj_chapter_titles = [
        str(c.get("title") or "").strip()
        for c in raw_proj_chapters
        if isinstance(c, dict) and str(c.get("title") or "").strip()
    ]
    if raw_proj_chapters and not line_timings:
        chapters = [
            {
                "timestamp": str(c.get("timestamp") or "00:00"),
                "start_sec": 0.0,
                "title": str(c.get("title") or "Overview").strip(),
            }
            for c in raw_proj_chapters
            if isinstance(c, dict) and str(c.get("title") or "").strip()
        ]
    else:
        chapters = build_auto_chapters(
            line_timings,
            chapter_titles=proj_chapter_titles or None,
            chapter_specs=[c for c in raw_proj_chapters if isinstance(c, dict)] or None,
        )

    merged_tags = list(tags or []) + [str(t) for t in (pmeta.get("tags") or []) if str(t).strip()]
    seo_tags: list[str] = []
    for t in merged_tags:
        clean_t = t.strip()
        if clean_t and clean_t.lower() not in {x.lower() for x in seo_tags}:
            seo_tags.append(clean_t)
        if len(seo_tags) >= 12:
            break
    if len(seo_tags) < 5:
        topic_words = [w.lower() for w in re.findall(r"[A-Za-z]{4,}", effective_title)][:4]
        defaults = [
            primary_keyword.lower(),
            " ".join(topic_words[:3]) if len(topic_words) >= 2 else "behavioral science",
            "cognitive psychology explained",
            "evolutionary behavior",
            "the curiosity catalogue",
        ]
        for d in defaults:
            if d and d.lower() not in {x.lower() for x in seo_tags} and len(seo_tags) < 8:
                seo_tags.append(d)

    comment = str(
        pinned_comment
        or pmeta.get("pinned_comment")
        or pmeta.get("comment_hook")
        or f"Have you noticed '{effective_title}' happening in your own day-to-day life? Tell us your story below."
    ).strip()

    live_binge = _load_recent_live_videos(exclude_slug=slug, limit=3)
    if live_binge and "youtu.be/" not in comment and "youtube.com/" not in comment:
        top_next = live_binge[0]
        comment = f"{comment}\n\nWatch next: {top_next['title']} -> {top_next['url']}"

    desc_hook = str(pmeta.get("description_hook") or "").strip()
    desc_body = str(pmeta.get("description_body") or "").strip()
    desc_lines: list[str] = []
    if desc_hook:
        desc_lines.append(desc_hook)
    else:
        desc_lines.append(f"{effective_title} — {hook_line.strip()}")
    if desc_body:
        desc_lines.extend(["", desc_body])
    if live_binge:
        desc_lines.extend(
            [
                "",
                "Watch Next (More Brain Glitches):",
                *[f"- {v['title']}: {v['url']}" for v in live_binge],
            ]
        )
    desc_lines.extend(
        [
            "",
            "Chapters:",
            *[f"{c['timestamp']} {c['title']}" for c in chapters],
            "",
            EDUCATIONAL_DISCLAIMER,
        ]
    )
    description_text = "\n".join(desc_lines).strip() + "\n"

    # Keep the episode's own distinct title rather than forcing every upload into 'Why You...'
    final_title = _trim_title(effective_title, max_chars=70)
    bg_rgb, accent_hex = pick_thumbnail_palette(slug)

    packaging = {
        "slug": slug,
        "topic_title": effective_title,
        "primary_keyword": primary_keyword,
        "title_variants": titles,
        "winning_hook_text": overlay_text,
        "thumbnail": {
            "path": str(out_dir / "thumbnail_1280x720.png"),
            "size": [1280, 720],
            "overlay_text": overlay_text,
            "palette_rgb": list(bg_rgb),
            "accent_color": accent_hex,
            "layer1_positive_prompt": thumb_prompts["positive_prompt"],
            "layer1_negative_prompt": thumb_prompts["negative_prompt"],
        },
        "chapters": chapters,
        "tags": seo_tags,
        "pinned_comment": comment,
    }
    metadata = {
        "title": final_title,
        "title_variants": titles,
        "description": description_text,
        "chapters": chapters,
        "tags": seo_tags,
        "pinned_comment": comment,
    }

    pkg_path = out_dir / "packaging.json"
    meta_path = out_dir / "metadata.json"
    desc_path = out_dir / "description.txt"
    thumb_path = out_dir / "thumbnail_1280x720.png"

    pkg_path.write_text(json.dumps(packaging, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    meta_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    desc_path.write_text(description_text, encoding="utf-8")
    if render_thumb_bg is not None or not thumb_path.exists():
        render_thumbnail_overlay(
            render_thumb_bg,
            overlay_text,
            thumb_path,
            growth_spec=gs,
            bg_rgb=bg_rgb,
            fill_color_override=accent_hex,
        )

    return {
        "packaging_json": pkg_path,
        "metadata_json": meta_path,
        "description_txt": desc_path,
        "thumbnail_png": thumb_path,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate YouTube packaging, SEO metadata, and 2-layer thumbnail.")
    parser.add_argument("--slug", required=True)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--timings", type=Path, default=None)
    parser.add_argument("--thumb-bg", type=Path, default=None)
    args = parser.parse_args()

    proj = BASE_DIR / "projects" / args.slug
    script = json.loads((proj / "script.json").read_text(encoding="utf-8"))
    prompts = json.loads((proj / "scenes_prompts.json").read_text(encoding="utf-8"))
    proj_meta_path = proj / "metadata.json"
    proj_meta = json.loads(proj_meta_path.read_text(encoding="utf-8")) if proj_meta_path.exists() else {}
    out_dir = args.out_dir or (BASE_DIR / "output" / args.slug)
    timings = json.loads(args.timings.read_text(encoding="utf-8")) if (args.timings and args.timings.exists()) else []
    title = str(proj_meta.get("title") or script.get("title") or args.slug.replace("-", " ").title())
    first_line = str((script.get("sentences") or [{}])[0].get("text") or "")
    thumb_action = str((prompts.get("scenes") or [{}])[0].get("prompt") or "")

    paths = build_packaging_bundle(
        slug=args.slug,
        topic_title=title,
        primary_keyword=title,
        hook_line=first_line,
        thumbnail_action=thumb_action,
        line_timings=timings,
        out_dir=out_dir,
        render_thumb_bg=args.thumb_bg,
        project_metadata=proj_meta,
    )

    # Automatically build a 1080x1920 vertical YouTube Short when the rendered 16:9 MP4 exists
    final_mp4 = BASE_DIR / "output" / f"{args.slug}_final.mp4"
    captions_srt = BASE_DIR / "output" / f"{args.slug}_captions.srt"
    if final_mp4.exists():
        try:
            import sys as _sys
            _sys.path.insert(0, str(Path(__file__).resolve().parent))
            from build_short import build_short
            short_out = out_dir / "short_1080x1920.mp4"
            overlay_txt = str(proj_meta.get("thumbnail_hook") or "").strip()
            build_short(
                video_path=final_mp4,
                out_path=short_out,
                title=title,
                hook_text=overlay_txt,
                srt_path=captions_srt if captions_srt.exists() else None,
            )
            paths["short_mp4"] = short_out
        except Exception as exc:
            print(f"Warning: automatic Short build skipped ({exc})", flush=True)

    print(json.dumps({k: str(v) for k, v in paths.items()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())