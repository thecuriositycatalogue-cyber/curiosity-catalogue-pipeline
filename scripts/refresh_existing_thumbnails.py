#!/usr/bin/env python3
"""Backfill existing YouTube videos on The Curiosity Catalogue with Ink Explainer-style thumbnails.

Fetches ALL videos (Public, Unlisted, Private/Scheduled) from the authenticated
channel via channels().list(mine=True) -> uploads playlist -> playlistItems().list(),
derives a punchy 2-4 word uppercase hook and a zero-text 2D comic scene prompt
(reusing curated local projects/<slug>/metadata.json presets when matched),
generates a full-bleed bright 16:9 comic thumbnail via Cloudflare Workers AI
(@cf/black-forest-labs/flux-1-schnell) + Pillow chunky #FFE600 / #FFFFFF outlined
hook text, and uploads it directly via youtube.thumbnails().set().
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import pick_next_topic as pnt  # noqa: E402
import set_thumbnail as st  # noqa: E402
import thumbnail_builder as tb  # noqa: E402
import upload_youtube as uy  # noqa: E402

BASE_DIR = SCRIPT_DIR.parent
DEFAULT_OUTPUT_DIR = BASE_DIR / "output" / "refreshed_thumbnails"
DEFAULT_PROJECTS_DIR = BASE_DIR / "projects"
DEFAULT_CLIENT_SECRETS = BASE_DIR / "client_secrets.json"
DEFAULT_TOKEN_FILE = BASE_DIR / "token.json"

HOOK_STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "to", "of", "in", "on", "at", "for", "with", "by", "from", "into", "about",
    "that", "this", "these", "those", "it", "its", "and", "or", "but", "as",
    "if", "so", "than", "too", "very", "just", "actually", "literally", "really",
    "ever", "still", "always", "never", "even", "only", "do", "does", "did",
    "have", "has", "had", "can", "could", "will", "would", "should", "may",
    "you", "your", "yourself", "yours", "we", "our", "us", "i", "my", "me",
    "they", "their", "them", "someone", "something", "people", "things", "thing",
    "how", "what", "when", "where", "who", "why", "here", "there", "make", "makes",
    "made", "get", "gets", "getting", "feel", "feels", "feeling", "every", "last",
    "suddenly", "after", "before", "while", "more", "most", "out", "loud", "always",
    "weren't", "wasn't", "isn't", "aren't", "don't", "doesn't", "didn't", "can't",
    "won't", "wouldn't", "couldn't", "shouldn't", "haven't", "hasn't", "it's",
    "that's", "here's", "there's", "what's", "who's", "you're", "we're", "they're",
    "i'm", "i've", "we've", "you've", "he's", "she's", "ain't",
}

SENSITIVE_PROMPT_REPLACEMENTS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(?:racists?|racism|bigots?|bigotry)\b", re.IGNORECASE), "tribal division"),
    (re.compile(r"\b(?:nazis?|fascists?|extremists?|terrorists?|terror)\b", re.IGNORECASE), "rival faction"),
    (re.compile(r"\b(?:slavery|slaves?)\b", re.IGNORECASE), "ancient hierarchy"),
    (re.compile(r"\b(?:suicide|self[- ]harm)\b", re.IGNORECASE), "inner struggle"),
    (re.compile(r"\b(?:murder\w*|killing|killed|kill|genocide|assault|rape|abuse)\b", re.IGNORECASE), "intense conflict"),
    (re.compile(r"\b(?:violent|violence|blood\w*|gore|corpse|dead|death|dying|die)\b", re.IGNORECASE), "danger"),
    (re.compile(r"\b(?:weapons?|guns?|bombs?|knife|knives)\b", re.IGNORECASE), "ancient obstacle"),
    (re.compile(r"\b(?:sex\w*|porn\w*|nude|naked|nsfw)\b", re.IGNORECASE), "social taboo"),
    (re.compile(r"\b(?:drugs?|addict\w*)\b", re.IGNORECASE), "brain craving"),
    (re.compile(r"\b(?:hate|hatred)\b", re.IGNORECASE), "distrust"),
    (re.compile(r"\b(?:war|wars)\b", re.IGNORECASE), "ancient rivalry"),
)

SAFE_GENERIC_SCENE_PROMPTS: dict[str, str] = {
    "savannah": (
        "bright sunny golden savannah plains with clear blue sky, fluffy clouds, and green acacia trees, "
        "two curious expressive round-head stickman characters facing each other across a line drawn in the sand "
        "while a third surprised stickman watches with wide eyes, vivid flat comic colors, dramatic motion lines"
    ),
    "street": (
        "bright lively city sidewalk under a sunny blue sky with colorful flat-colored buildings and green trees, "
        "expressive round-head stickman character stopping suddenly with a glowing lightbulb above his head "
        "while a small group of surprised stickmen react around him, energetic comic storytelling scene"
    ),
    "brain_room": (
        "colorful sunlit pastel studio room with bright windows, bookshelves, potted plants, "
        "expressive round-head stickman character staring wide-eyed at a giant colorful comic brain prop "
        "with spinning gears and sparks floating above a table, lively educational explainer scene"
    ),
    "office": (
        "bright cheerful sunlit modern office room with pastel walls, wide window showing blue sky, desk, and plants, "
        "expressive round-head stickman character throwing hands up in dramatic realization "
        "with colorful floating shapes and comic exclamation bursts around him"
    ),
}

CURATED_HOOK_RULES: tuple[tuple[str, str], ...] = (
    ("sound smarter", "BRAIN = MOUTH?"),
    ("smarter in your head", "BRAIN = MOUTH?"),
    ("brain freeze", "5:00 FREEZE"),
    ("small things make you cry", "WHY CRY?"),
    ("quietest person", "CALM WINS"),
    ("cringe", "WHY CRINGE?"),
    ("waiting for bad news", "WAIT = PAIN?"),
    ("speeds up", "TIME GLITCH?"),
    ("year feels faster", "TIME GLITCH?"),
    ("sound of your voice", "NOT MY VOICE"),
    ("own voice", "NOT MY VOICE"),
    ("goosebumps", "SOUND = CHILLS"),
    ("music gives you chills", "SOUND = CHILLS"),
    ("remember names", "NAME DELETED"),
    ("forget someone's name", "NAME DELETED"),
    ("yawn", "BRAIN COPYCAT"),
    ("watched", "BEING WATCHED?"),
    ("compliment", "PRAISE PANIC"),
    ("procrastinat", "FAKE LAZY?"),
    ("avoid doing things", "FAKE LAZY?"),
    ("weren't always", "WHAT CHANGED?"),
    ("what changed it", "WHAT CHANGED?"),
)

ENV_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("savannah", ("evolution", "ancest", "surviv", "predator", "tribe", "hunter", "ancient", "savannah", "ostrac")),
    ("street", ("crowd", "street", "public", "social", "voice", "stranger", "conversation", "meeting", "talk")),
    ("brain_room", ("brain", "memory", "sleep", "night", "dopamine", "focus", "mind", "cringe", "dream", "time", "music")),
)


def _slugify(text: str, max_len: int = 48) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug[:max_len].strip("-") or "video"


def _deterministic_seed(video_id: str) -> int:
    digest = hashlib.sha256(video_id.encode("utf-8")).hexdigest()[:8]
    return max(1, int(digest, 16) % 2_147_483_647)


def _strip_noise_for_prompt(text: str) -> str:
    """Remove URLs, timestamps, hashtags, emojis, digits, and moderation-sensitive terms for FLUX."""
    cleaned = re.sub(r"https?://\S+", " ", text)
    cleaned = re.sub(r"\b\d{1,2}:\d{2}(?::\d{2})?\b", " ", cleaned)
    cleaned = re.sub(r"#\w+", " ", cleaned)
    for pattern, replacement in SENSITIVE_PROMPT_REPLACEMENTS:
        cleaned = pattern.sub(replacement, cleaned)
    cleaned = re.sub(r"[^A-Za-z ,'-]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,'-")
    return cleaned


def _build_safe_generic_spec(spec: tb.ThumbnailSpec) -> tb.ThumbnailSpec:
    """Return a copy of spec using a guaranteed moderation-safe generic bright comic prompt."""
    safe_prompt = SAFE_GENERIC_SCENE_PROMPTS.get(spec.env_theme, SAFE_GENERIC_SCENE_PROMPTS["office"])
    return tb.ThumbnailSpec(
        label=spec.label,
        headline=spec.headline,
        scene_prompt=safe_prompt,
        headline_color=spec.headline_color,
        env_theme=spec.env_theme,
        expression=spec.expression,
        metaphor=spec.metaphor,
        persona=spec.persona,
    )


def infer_env_theme(title: str, description: str = "") -> str:
    """Choose a bright, vivid Ink Explainer environment theme matching the video topic."""
    haystack = f"{title} {description[:320]}".lower()
    for theme, keywords in ENV_KEYWORDS:
        if any(kw in haystack for kw in keywords):
            return theme
    return "office"


def derive_hook_headline(title: str) -> str:
    """Derive a punchy 2-4 word uppercase hook headline from a video title."""
    raw = title.strip()
    low = raw.lower()
    for phrase, hook in CURATED_HOOK_RULES:
        if phrase in low:
            return tb.validate_headline_word_count(hook)

    raw_tokens = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", raw)
    words = [
        tok.upper()
        for tok in raw_tokens
        if tok.lower().replace("\u2019", "'") not in HOOK_STOP_WORDS and len(tok.replace("'", "")) > 1
    ]
    if len(words) == 1:
        chosen = ["WHY", words[0]]
    elif len(words) >= 2:
        chosen = words[:3]
    else:
        chosen = ["WAIT", "WHAT"]

    headline = " ".join(chosen)
    if "?" in raw or low.startswith(("why ", "how ", "what ", "do ", "does ", "is ", "are ")):
        if not headline.endswith(("?", "!")):
            headline = f"{headline}?"
    return tb.validate_headline_word_count(headline)


def _build_scene_prompt_from_metadata(title: str, description: str, env_theme: str) -> str:
    """Build a vivid, zero-text 2D comic scene description from title and description."""
    theme_setting = {
        "savannah": "bright sunny golden savannah plains with clear blue sky, fluffy clouds, and green acacia trees",
        "street": "bright lively city sidewalk under a sunny blue sky with colorful flat-colored buildings and trees",
        "brain_room": "colorful sunlit pastel studio room with bright windows, bookshelves, plants, and vivid floating brain metaphors",
        "office": "bright cheerful sunlit modern office room with pastel walls, wide window showing blue sky, desk, and plants",
    }[env_theme]

    clean_title = _strip_noise_for_prompt(title)
    first_desc = ""
    for line in description.splitlines():
        candidate = _strip_noise_for_prompt(line)
        if len(candidate.split()) >= 5:
            first_desc = " ".join(candidate.split()[:18])
            break

    concept_parts = [clean_title.lower()] if clean_title else ["everyday human psychology puzzle"]
    if first_desc and first_desc.lower() not in concept_parts[0]:
        concept_parts.append(first_desc.lower())

    concept = ", visually showing ".join(concept_parts)
    return (
        f"{theme_setting}, dramatic expressive round-head stickman character in exaggerated reaction pose "
        f"with wide eyes and comic motion lines illustrating {concept}, "
        "bold colorful props and energetic storytelling composition with another surprised stickman reacting nearby"
    )


def load_local_project_catalog(projects_dir: Path = DEFAULT_PROJECTS_DIR) -> list[dict[str, Any]]:
    """Index local projects/<slug>/metadata.json files for exact/similar title matching."""
    catalog: list[dict[str, Any]] = []
    if not projects_dir.exists():
        return catalog
    for meta_path in sorted(projects_dir.glob("*/metadata.json")):
        slug = meta_path.parent.name
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        title = str(meta.get("title") or slug.replace("-", " ").title()).strip()
        catalog.append(
            {
                "slug": slug,
                "title": title,
                "description_hook": str(meta.get("description_hook") or ""),
                "ab_variants": list(meta.get("ab_variants") or []),
            }
        )
    return catalog


def _match_local_project(title: str, catalog: list[dict[str, Any]]) -> dict[str, Any] | None:
    cand_clean = pnt.clean_text(title)
    best: tuple[float, dict[str, Any]] | None = None
    for entry in catalog:
        if pnt.clean_text(entry["title"]) == cand_clean or pnt.clean_text(entry["slug"].replace("-", " ")) == cand_clean:
            return entry
        sim = pnt.compute_similarity(title, entry["title"], similarity_threshold=0.72)
        if sim["is_duplicate"]:
            score = float(sim["score"])
            if best is None or score > best[0]:
                best = (score, entry)
    return best[1] if best else None


def derive_thumbnail_spec_for_video(
    video: dict[str, Any],
    *,
    projects_catalog: list[dict[str, Any]] | None = None,
    index: int = 0,
) -> tuple[tb.ThumbnailSpec, str | None]:
    """Return (ThumbnailSpec, matched_local_slug_or_None) for an existing YouTube video."""
    title = str(video.get("title") or "").strip()
    description = str(video.get("description") or "").strip()
    matched = _match_local_project(title, projects_catalog or [])

    if matched is not None:
        slug = matched["slug"]
        if slug in tb.PROJECT_THUMB_PRESETS:
            preset = tb.PROJECT_THUMB_PRESETS[slug][0]
            return preset, slug

        headline = ""
        ab = matched.get("ab_variants") or []
        if ab and isinstance(ab[0], dict):
            raw_h = str(ab[0].get("headline") or "").strip()
            if raw_h:
                try:
                    headline = tb.validate_headline_word_count(raw_h.upper())
                except ValueError:
                    headline = ""
        if not headline:
            headline = derive_hook_headline(matched["title"] or title)

        env_theme = infer_env_theme(title, description or matched.get("description_hook", ""))
        prompt = _build_scene_prompt_from_metadata(title, description or matched.get("description_hook", ""), env_theme)
        color = tb.YELLOW_HOOK if index % 2 == 0 else tb.WHITE_HOOK
        return (
            tb.ThumbnailSpec(
                label="A",
                headline=headline,
                scene_prompt=prompt,
                headline_color=color,
                env_theme=env_theme,
                expression="shocked",
                metaphor="brain",
            ),
            slug,
        )

    env_theme = infer_env_theme(title, description)
    headline = derive_hook_headline(title)
    prompt = _build_scene_prompt_from_metadata(title, description, env_theme)
    color = tb.YELLOW_HOOK if index % 2 == 0 else tb.WHITE_HOOK
    return (
        tb.ThumbnailSpec(
            label="A",
            headline=headline,
            scene_prompt=prompt,
            headline_color=color,
            env_theme=env_theme,
            expression="shocked",
            metaphor="brain",
        ),
        None,
    )


def fetch_all_channel_videos_with_descriptions(youtube: Any) -> tuple[str, list[dict[str, Any]]]:
    """Fetch ALL videos (Public, Unlisted, Private/Scheduled) including descriptions from uploads playlist."""
    ch_resp = youtube.channels().list(part="id,snippet,contentDetails", mine=True).execute()
    channels = ch_resp.get("items") or []
    if not channels:
        raise RuntimeError("No YouTube channel found for the authenticated OAuth credentials.")

    channel = channels[0]
    channel_title = str((channel.get("snippet") or {}).get("title") or "Unknown Channel")
    uploads_playlist_id = ((channel.get("contentDetails") or {}).get("relatedPlaylists") or {}).get("uploads")
    if not uploads_playlist_id:
        raise RuntimeError(f"Could not locate uploads playlist for channel '{channel_title}'.")

    videos: list[dict[str, Any]] = []
    page_token: str | None = None
    while True:
        kwargs: dict[str, Any] = {
            "part": "snippet,contentDetails,status",
            "playlistId": uploads_playlist_id,
            "maxResults": 50,
        }
        if page_token:
            kwargs["pageToken"] = page_token
        resp = youtube.playlistItems().list(**kwargs).execute()
        for item in resp.get("items") or []:
            snippet = item.get("snippet") or {}
            content = item.get("contentDetails") or {}
            status = item.get("status") or {}
            vid = str(content.get("videoId") or (snippet.get("resourceId") or {}).get("videoId") or "").strip()
            title = str(snippet.get("title") or "").strip()
            if not vid or title.lower() == "deleted video":
                continue
            videos.append(
                {
                    "video_id": vid,
                    "title": title,
                    "description": str(snippet.get("description") or "").strip(),
                    "privacy_status": str(status.get("privacyStatus") or ""),
                    "published_at": str(snippet.get("publishedAt") or ""),
                }
            )
        page_token = resp.get("nextPageToken")
        if not page_token:
            break

    print(
        f"Fetched {len(videos)} video(s) from '{channel_title}' (uploads={uploads_playlist_id}).",
        flush=True,
    )
    return channel_title, videos


def refresh_channel_thumbnails(
    youtube: Any,
    *,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    projects_dir: Path = DEFAULT_PROJECTS_DIR,
    dry_run: bool = False,
    limit: int | None = None,
    only_recent: int | None = None,
    only_local_projects: bool = False,
    video_id_filter: str | None = None,
    provider_name: str = "cloudflare",
    use_ai: bool = True,
    strict: bool = True,
    force: bool = False,
    delay_sec: float = 1.0,
    opener: Any = None,
    sleep_fn: Any = time.sleep,
) -> list[dict[str, Any]]:
    """Generate Ink Explainer thumbnails for existing videos and upload via thumbnails().set()."""
    output_dir.mkdir(parents=True, exist_ok=True)
    channel_title, videos = fetch_all_channel_videos_with_descriptions(youtube)
    catalog = load_local_project_catalog(projects_dir)

    if video_id_filter:
        videos = [v for v in videos if v["video_id"] == video_id_filter.strip()]
    if only_local_projects:
        videos = [v for v in videos if _match_local_project(v["title"], catalog) is not None]
        print(f"Filtered to {len(videos)} video(s) matching local projects/ directory.", flush=True)
    if only_recent is not None and only_recent >= 0:
        videos = sorted(videos, key=lambda v: str(v.get("published_at") or ""), reverse=True)[:only_recent]
        print(f"Filtered to {len(videos)} most recent video(s) (--only-recent {only_recent}).", flush=True)
    if limit is not None and limit >= 0:
        videos = videos[:limit]

    report: list[dict[str, Any]] = []

    for idx, video in enumerate(videos):
        vid = video["video_id"]
        title = video["title"]
        privacy = video.get("privacy_status") or "unknown"
        spec, matched_slug = derive_thumbnail_spec_for_video(video, projects_catalog=catalog, index=idx)

        safe_slug = matched_slug or _slugify(title)
        bg_path = output_dir / "backgrounds" / f"{vid}_{safe_slug}_bg.png"
        png_path = output_dir / f"{vid}_{safe_slug}_thumb.png"

        print(
            f"[{idx + 1}/{len(videos)}] {vid} ({privacy}) | {title!r} -> hook={spec.headline!r} "
            f"(preset={matched_slug or 'derived'}, theme={spec.env_theme})",
            flush=True,
        )

        try:
            if use_ai:
                try:
                    bg_img, bg_source = tb.generate_thumbnail_background(
                        spec,
                        bg_path,
                        provider_name=provider_name,
                        seed=_deterministic_seed(vid),
                        force=force,
                        allow_fallback=not strict,
                        opener=opener,
                        sleep_fn=sleep_fn,
                    )
                except Exception as ai_exc:
                    if "HTTP Error 400" not in str(ai_exc) and "Bad Request" not in str(ai_exc):
                        raise
                    print(
                        f"  -> Prompt hit HTTP 400 on {vid} ({ai_exc}); retrying once with safe comic scene prompt...",
                        file=sys.stderr,
                        flush=True,
                    )
                    safe_spec = _build_safe_generic_spec(spec)
                    bg_img, bg_source = tb.generate_thumbnail_background(
                        safe_spec,
                        bg_path,
                        provider_name=provider_name,
                        seed=_deterministic_seed(f"{vid}_safe"),
                        force=True,
                        allow_fallback=not strict,
                        opener=opener,
                        sleep_fn=sleep_fn,
                    )
                    bg_source = f"{bg_source}_safe_retry"
                    spec = safe_spec
            else:
                bg_img = tb._generate_fallback_background(spec, seed_prefix=f"{vid}_{safe_slug}")
                bg_path.parent.mkdir(parents=True, exist_ok=True)
                bg_img.save(bg_path, format="PNG")
                bg_source = "bright_svg_no_ai"

            final_img = tb.composite_hook_text(
                bg_img,
                spec.headline,
                text_color=spec.headline_color,
            )
            final_img.save(png_path, format="PNG")
        except Exception as exc:
            print(f"  -> ERROR processing {vid} ({title!r}): {exc}", file=sys.stderr, flush=True)
            report.append(
                {
                    "video_id": vid,
                    "title": title,
                    "privacy_status": privacy,
                    "matched_slug": matched_slug,
                    "headline": spec.headline,
                    "env_theme": spec.env_theme,
                    "status": "failed",
                    "error": str(exc),
                }
            )
            continue

        entry: dict[str, Any] = {
            "video_id": vid,
            "title": title,
            "privacy_status": privacy,
            "matched_slug": matched_slug,
            "headline": spec.headline,
            "headline_color": spec.headline_color,
            "env_theme": spec.env_theme,
            "scene_prompt": spec.scene_prompt,
            "bg_source": bg_source,
            "thumbnail_path": str(png_path),
            "status": "dry_run_preview",
        }

        if not dry_run:
            try:
                upload_res = st.set_thumbnail(youtube, vid, image_path=png_path)
                entry["status"] = upload_res.get("status", "uploaded")
                entry["upload_result"] = upload_res
                print(f"  -> Uploaded new thumbnail to {vid} ({entry['status']})", flush=True)
            except Exception as upload_exc:
                entry["status"] = "upload_failed"
                entry["error"] = str(upload_exc)
                print(f"  -> WARNING: thumbnail upload failed for {vid} ({upload_exc}); continuing.", file=sys.stderr, flush=True)
        else:
            print(f"  -> DRY RUN: saved preview only to {png_path}", flush=True)

        report.append(entry)
        if delay_sec > 0 and idx < len(videos) - 1:
            sleep_fn(delay_sec)

    manifest_path = output_dir / "refresh_report.json"
    manifest_payload = {
        "channel": channel_title,
        "dry_run": dry_run,
        "count": len(report),
        "videos": report,
    }
    manifest_path.write_text(json.dumps(manifest_payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote thumbnail backfill report: {manifest_path} ({len(report)} video(s))", flush=True)

    summary_file = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_file:
        lines = [
            f"## Thumbnail Refresh ({'DRY RUN' if dry_run else 'LIVE UPLOAD'}) — {channel_title}",
            "",
            "| Video ID | Privacy | Title | Hook Text | Preset | Status |",
            "|---|---|---|---|---|---|",
        ]
        for row in report:
            safe_title = row["title"].replace("|", "/")
            lines.append(
                f"| `{row['video_id']}` | `{row['privacy_status']}` | {safe_title} | "
                f"**{row['headline']}** | `{row['matched_slug'] or 'auto'}` | `{row['status']}` |"
            )
        with open(summary_file, "a", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")

    succeeded = sum(1 for r in report if r.get("status") not in {"failed", "upload_failed"})
    if videos and succeeded == 0:
        raise RuntimeError(f"All {len(videos)} video thumbnail refreshes failed; see {manifest_path}")

    return report


def _build_youtube_client(client_secrets: Path, token_path: Path) -> Any:
    from googleapiclient.discovery import build

    creds = uy.get_credentials(client_secrets, token_path, auth_mode="console")
    return build("youtube", "v3", credentials=creds, cache_discovery=False)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Replace existing YouTube video thumbnails with Ink Explainer-style FLUX + Pillow thumbnails."
    )
    parser.add_argument("--client-secrets", type=Path, default=DEFAULT_CLIENT_SECRETS)
    parser.add_argument("--token", type=Path, default=DEFAULT_TOKEN_FILE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--projects-dir", type=Path, default=DEFAULT_PROJECTS_DIR)
    parser.add_argument("--dry-run", action="store_true", help="Generate preview PNGs locally without calling thumbnails().set()")
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on number of videos to process")
    parser.add_argument("--only-recent", type=int, default=None, help="Only process the N most recent uploads (sorted newest-first by publishedAt)")
    parser.add_argument("--only-local-projects", action="store_true", help="Only process videos matching a local projects/<slug>/metadata.json")
    parser.add_argument("--video-id", default=None, help="Optional single YouTube video ID to refresh")
    parser.add_argument("--provider", choices=["cloudflare", "auto", "pollinations"], default="cloudflare")
    parser.add_argument("--no-ai", action="store_true", help="Use bright comic SVG fallback instead of AI image generation (local testing)")
    parser.add_argument("--allow-fallback", action="store_true", help="Allow bright SVG fallback if Cloudflare Workers AI errors")
    parser.add_argument("--force", action="store_true", help="Regenerate cached background PNGs")
    parser.add_argument("--delay", type=float, default=1.0, help="Pause between videos in seconds (default: 1.0)")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    youtube = _build_youtube_client(args.client_secrets, args.token)
    refresh_channel_thumbnails(
        youtube,
        output_dir=args.output_dir,
        projects_dir=args.projects_dir,
        dry_run=args.dry_run,
        limit=args.limit,
        only_recent=args.only_recent,
        only_local_projects=args.only_local_projects,
        video_id_filter=args.video_id,
        provider_name=args.provider,
        use_ai=not args.no_ai,
        strict=not (args.allow_fallback or args.no_ai),
        force=args.force,
        delay_sec=args.delay,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
