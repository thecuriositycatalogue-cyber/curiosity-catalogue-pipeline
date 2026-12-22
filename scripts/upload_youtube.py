#!/usr/bin/env python3
"""Resumable YouTube Data API v3 uploader and OAuth authenticator for Zenn."""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import http.client
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

import httplib2
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from googleapiclient.http import MediaFileUpload

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from set_thumbnail import set_thumbnail  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

SCOPES = [
    "https://www.googleapis.com/auth/youtube.upload",
    "https://www.googleapis.com/auth/youtube.force-ssl",
    "https://www.googleapis.com/auth/yt-analytics.readonly",
]

BASE_DIR = Path.home() / "youtube-channel"
DEFAULT_OUTPUT_DIR = BASE_DIR / "output"
DEFAULT_CLIENT_SECRETS = BASE_DIR / "client_secrets.json"
DEFAULT_TOKEN_FILE = BASE_DIR / "token.json"
CHUNK_SIZE_BYTES = 1024 * 1024 * 4  # 4 MiB resumable chunks
DEFAULT_LANGUAGE = "en-US"
PLAYLIST_RULES: list[tuple[str, tuple[str, ...]]] = [
    (
        "Brain & Focus",
        (
            "focus", "dopamine", "attention", "procrastinat", "brain freeze",
            "working memory", "prefrontal", "amygdala", "burnout", "sleep",
            "fatigue", "productivity", "discipline", "habit",
        ),
    ),
    (
        "Evolutionary Psychology",
        (
            "evolution", "ancient", "ancestral", "survival", "biology",
            "tribes", "hunter", "instinct", "nervous system", "night",
        ),
    ),
    (
        "Human Behavior",
        (
            "behavior", "behaviour", "charisma", "composure", "persuasion",
            "compliance", "manipulation", "money", "pricing", "decision",
            "social", "psychology", "harvard", "stanford",
        ),
    ),
]
DEFAULT_PLAYLIST_TITLE = "Human Behavior"
EST_TZ = timezone(timedelta(hours=-5), name="EST")
IST_TZ = timezone(timedelta(hours=5, minutes=30), name="IST")
PEAK_WINDOW_START_MINUTES = 12 * 60  # 12:00 PM EST (10:30 PM IST)
PEAK_WINDOW_END_MINUTES = 16 * 60    # 4:00 PM EST (2:30 AM IST)
RETRIABLE_STATUS_CODES = {500, 502, 503, 504}
RETRIABLE_EXCEPTIONS = (httplib2.HttpLib2Error, IOError, http.client.HTTPException)
MAX_RETRIES = 8


def normalize_us_language(raw: str | None) -> str:
    """Normalize English/empty language values to explicit US English ('en-US')."""
    if not raw:
        return DEFAULT_LANGUAGE
    cleaned = raw.strip().replace("_", "-")
    if cleaned.lower() in {"en", "en-us", "english"}:
        return DEFAULT_LANGUAGE
    return cleaned


def is_in_us_peak_window(dt_est: datetime) -> bool:
    """Return True if dt_est falls inside 12:00 PM - 4:00 PM EST (10:30 PM - 2:30 AM IST)."""
    mins = dt_est.hour * 60 + dt_est.minute
    return PEAK_WINDOW_START_MINUTES <= mins <= PEAK_WINDOW_END_MINUTES and (
        mins < PEAK_WINDOW_END_MINUTES or dt_est.second == 0
    )


def resolve_schedule_time(
    schedule_arg: str,
    now_utc: datetime | None = None,
    *,
    rng: random.Random | None = None,
) -> dict[str, Any]:
    """Parse --schedule value or pick a random time in the 17:00:00Z-21:00:00Z US peak window."""
    now_utc = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    raw = schedule_arg.strip()
    low = raw.lower()

    if low in {"", "auto", "next", "peak"}:
        rand = rng or random
        offset_minutes = rand.randint(0, 4 * 60)  # 17:00:00Z .. 21:00:00Z inclusive
        today_window_start = now_utc.replace(hour=17, minute=0, second=0, microsecond=0)
        if now_utc >= today_window_start:
            candidate_utc = today_window_start + timedelta(days=1, minutes=offset_minutes)
        else:
            candidate_utc = today_window_start + timedelta(minutes=offset_minutes)
            if candidate_utc <= now_utc + timedelta(minutes=30):
                candidate_utc += timedelta(days=1)
        dt_est = candidate_utc.astimezone(EST_TZ)
    else:
        cleaned = re.sub(r"\s+EST$", "", raw, flags=re.IGNORECASE).strip()
        time_only = re.match(r"^(\d{1,2}):(\d{2})(?::(\d{2}))?$", cleaned)
        if time_only:
            hh, mm, ss = int(time_only.group(1)), int(time_only.group(2)), int(time_only.group(3) or 0)
            now_est = now_utc.astimezone(EST_TZ)
            dt_est = now_est.replace(hour=hh, minute=mm, second=ss, microsecond=0)
            if dt_est <= now_est + timedelta(minutes=5):
                dt_est += timedelta(days=1)
        else:
            iso_str = cleaned[:-1] + "+00:00" if cleaned.endswith("Z") else cleaned
            parsed = datetime.fromisoformat(iso_str)
            if parsed.tzinfo is None:
                dt_est = parsed.replace(tzinfo=EST_TZ)
            else:
                dt_est = parsed.astimezone(EST_TZ)

    dt_utc = dt_est.astimezone(timezone.utc)
    if dt_utc <= now_utc:
        raise ValueError(f"--schedule time must be in the future (got {dt_est.isoformat()}).")

    dt_ist = dt_utc.astimezone(IST_TZ)
    in_peak = is_in_us_peak_window(dt_est)
    if not in_peak:
        print(
            f"Warning: scheduled time {dt_est.strftime('%Y-%m-%d %I:%M %p EST')} "
            f"({dt_ist.strftime('%I:%M %p IST')}) is outside the US peak window "
            "(12:00 PM - 4:00 PM EST / 10:30 PM - 2:30 AM IST).",
            file=sys.stderr,
            flush=True,
        )

    return {
        "publish_at_utc": dt_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "publish_at_est": dt_est.strftime("%Y-%m-%d %I:%M %p EST"),
        "publish_at_ist": dt_ist.strftime("%Y-%m-%d %I:%M %p IST"),
        "in_us_peak_window": in_peak,
    }


def clean_markdown_value(text: str) -> str:
    """Strip outer code fences or inline backticks from a parsed section."""
    stripped = text.strip()
    fence = re.match(r"^```[a-zA-Z0-9_-]*\n(.*)\n```$", stripped, flags=re.DOTALL)
    if fence:
        return fence.group(1).strip()
    if stripped.startswith("`") and stripped.endswith("`") and "\n" not in stripped:
        return stripped[1:-1].strip()
    return stripped


def trim_tags_under_limit(tags: list[str], max_chars: int = 500) -> list[str]:
    """Deduplicate, sanitize, and keep comma-joined YouTube tags strictly under max_chars."""
    deduped: list[str] = []
    seen: set[str] = set()
    total_len = 0
    for raw_tag in tags:
        tag = str(raw_tag).strip().lstrip("-* ").strip().strip('"').strip("'")
        if not tag or len(tag) > 100:
            continue
        low = tag.lower()
        if low in seen:
            continue
        added_len = len(tag) + (1 if deduped else 0)
        if total_len + added_len >= max_chars:
            break
        seen.add(low)
        deduped.append(tag)
        total_len += added_len
    return deduped


def _format_chapter_timestamp(seconds: float) -> str:
    """Format non-negative seconds as MM:SS (or H:MM:SS when >= 1 hour)."""
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


def _parse_timestamp_to_seconds(ts: str) -> float | None:
    """Parse MM:SS or HH:MM:SS (with optional ,ms/.ms) into seconds."""
    cleaned = ts.strip().replace(",", ".")
    match = re.match(r"^(?:(\d+):)?(\d{1,2}):(\d{2}(?:\.\d+)?)$", cleaned)
    if not match:
        return None
    hours = int(match.group(1) or 0)
    mins = int(match.group(2))
    secs = float(match.group(3))
    return hours * 3600 + mins * 60 + secs


def parse_srt_entries(srt_path: Path) -> list[tuple[float, str]]:
    """Parse an SRT caption file into ordered (start_seconds, caption_text) entries."""
    if not srt_path.exists():
        return []
    raw = srt_path.read_text(encoding="utf-8", errors="ignore")
    entries: list[tuple[float, str]] = []
    for block in re.split(r"\n\s*\n", raw.strip()):
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if len(lines) < 2:
            continue
        ts_line = next((ln for ln in lines if "-->" in ln), "")
        if not ts_line:
            continue
        start_raw = ts_line.split("-->", 1)[0].strip()
        start_sec = _parse_timestamp_to_seconds(start_raw)
        if start_sec is None:
            continue
        ts_idx = lines.index(ts_line)
        text = " ".join(lines[ts_idx + 1 :]).strip()
        entries.append((start_sec, text))
    return entries


def sync_chapters_with_srt(chapters: list[Any], captions_path: Path | None) -> list[str]:
    """Build formatted 'MM:SS Title' chapter lines, snapping timestamps to captions.srt cues."""
    srt_entries = parse_srt_entries(captions_path) if captions_path and captions_path.exists() else []
    synced: list[tuple[float, str]] = []
    used_titles: set[str] = set()

    for idx, item in enumerate(chapters):
        fallback_sec: float | None = None
        match_cue = ""
        title = ""

        if isinstance(item, str):
            m = re.match(r"^\s*(\d+:\d{2}(?::\d{2})?)\s+(.+?)\s*$", item)
            if not m:
                continue
            fallback_sec = _parse_timestamp_to_seconds(m.group(1))
            title = m.group(2).strip()
        elif isinstance(item, dict):
            title = str(item.get("title") or item.get("label") or "").strip()
            match_cue = str(item.get("match") or item.get("cue") or "").strip()
            raw_ts = item.get("timestamp") or item.get("time") or ""
            if raw_ts:
                fallback_sec = _parse_timestamp_to_seconds(str(raw_ts))
            elif item.get("start_sec") is not None:
                fallback_sec = float(item["start_sec"])
        else:
            continue

        if not title or title.lower() in used_titles:
            continue

        resolved_sec: float | None = 0.0 if idx == 0 else None
        if resolved_sec is None and srt_entries and match_cue:
            cue_low = match_cue.lower()
            for start_sec, caption_text in srt_entries:
                if cue_low in caption_text.lower():
                    resolved_sec = start_sec
                    break
        if resolved_sec is None:
            resolved_sec = fallback_sec
        if resolved_sec is None:
            continue

        used_titles.add(title.lower())
        synced.append((max(0.0, resolved_sec), title))

    synced.sort(key=lambda pair: pair[0])
    if synced and synced[0][0] != 0.0:
        synced[0] = (0.0, synced[0][1])
    return [f"{_format_chapter_timestamp(sec)} {title}" for sec, title in synced]


def load_project_metadata(metadata_path: Path, captions_path: Path | None = None) -> dict[str, Any]:
    """Load projects/<slug>/metadata.json and compose YouTube-ready SEO metadata."""
    raw = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected JSON object in {metadata_path}")

    title = str(raw.get("title") or "").strip()[:100]

    chapters_raw = raw.get("chapters") or []
    chapter_lines = sync_chapters_with_srt(chapters_raw, captions_path) if isinstance(chapters_raw, list) else []
    chapters_block = "\n".join(chapter_lines)

    description = str(raw.get("description") or "").strip()
    hook = str(raw.get("description_hook") or raw.get("hook") or "").strip()
    resource_line = str(raw.get("resource_line") or "").strip()
    body_text = str(raw.get("description_body") or raw.get("long_description") or "").strip()

    if hook or body_text:
        parts: list[str] = []
        if hook:
            parts.append(hook)
        if resource_line:
            parts.append(resource_line)
        if chapters_block:
            parts.append(f"Chapters:\n{chapters_block}")
        if body_text:
            parts.append(body_text)
        description = "\n\n".join(parts)
    elif chapters_block:
        chapters_pattern = re.compile(r"(?:^|\n{1,2})Chapters:\n(?:\d+:\d{2}(?::\d{2})?\s+.*(?:\n|$))+", flags=re.IGNORECASE)
        if chapters_pattern.search(description):
            description = chapters_pattern.sub(f"\n\nChapters:\n{chapters_block}\n", description).strip()
        else:
            description = f"{description}\n\nChapters:\n{chapters_block}".strip() if description else f"Chapters:\n{chapters_block}"

    raw_tags = raw.get("tags") or []
    if isinstance(raw_tags, str):
        tag_list = re.split(r"[,\n]+", raw_tags)
    elif isinstance(raw_tags, list):
        tag_list = [str(t) for t in raw_tags]
    else:
        tag_list = []
    tags = trim_tags_under_limit(tag_list, max_chars=500)

    category_raw = str(raw.get("category_id") or raw.get("categoryId") or "").strip()
    cat_match = re.search(r"\b(\d{1,2})\b", category_raw)
    category_id = cat_match.group(1) if cat_match else ""

    privacy_raw = str(raw.get("privacy") or "").strip().lower()
    privacy = privacy_raw if privacy_raw in {"private", "unlisted", "public"} else ""

    language_raw = str(raw.get("language") or "").strip()
    language = normalize_us_language(language_raw) if language_raw else ""

    playlist = str(raw.get("playlist") or "").strip()
    comment_hook = str(
        raw.get("comment_hook") or raw.get("first_comment") or raw.get("pinned_comment") or ""
    ).strip()

    out: dict[str, Any] = {}
    if title:
        out["title"] = title
    if description:
        out["description"] = description
    if tags:
        out["tags"] = tags
    if category_id:
        out["category_id"] = category_id
    if privacy:
        out["privacy"] = privacy
    if language:
        out["language"] = language
    if playlist:
        out["playlist"] = playlist
    if comment_hook:
        out["first_comment"] = comment_hook
    return out


def parse_package_markdown(package_path: Path) -> dict[str, Any]:
    """Parse title, description, chapters, tags, and settings from <slug>_package.md."""
    raw = package_path.read_text(encoding="utf-8")
    sections: dict[str, list[str]] = {}
    current_key: str | None = None

    for line in raw.splitlines():
        heading = re.match(r"^#{1,4}\s+(.+?)\s*$", line)
        if heading:
            current_key = heading.group(1).strip().lower()
            sections.setdefault(current_key, [])
            continue
        kv = re.match(
            r"^(?:\*\*)?(title|description|tags|category|category_id|privacy|language|captions_language)(?:\*\*)?:\s*(.*)$",
            line.strip(),
            flags=re.IGNORECASE,
        )
        if kv and current_key is None:
            key = kv.group(1).lower()
            sections.setdefault(key, [])
            if kv.group(2):
                sections[key].append(kv.group(2))
            current_key = key
            continue
        if current_key is not None:
            sections[current_key].append(line)

    def find_section(*candidates: str) -> str:
        for cand in candidates:
            for key, lines in sections.items():
                if cand in key:
                    val = clean_markdown_value("\n".join(lines))
                    if val:
                        return val
        return ""

    title = find_section("selected title", "final title", "top 3", "title")
    if title:
        first_line = next((ln.strip() for ln in title.splitlines() if ln.strip()), "")
        first_line = re.sub(
            r"^(?:[-*]\s+|\d+\.\s+|(?:\*\*)?(?:Option|Variant|Title)\s*[A-C]?(?:\*\*)?:\s*)",
            "",
            first_line,
            flags=re.IGNORECASE,
        ).strip()
        title = first_line[:100]

    description = find_section("seo description", "description")
    chapters = find_section("chapters", "timestamps")
    if chapters and chapters not in description:
        description = f"{description}\n\nChapters:\n{chapters}".strip() if description else chapters

    raw_tags = find_section("tags", "keywords")
    tags: list[str] = []
    if raw_tags:
        for part in re.split(r"[,\n]+", raw_tags):
            tag = part.strip().lstrip("-* ").strip().strip('"').strip("'")
            if tag and len(tag) <= 100:
                tags.append(tag)
        tags = trim_tags_under_limit(tags, max_chars=500)

    category_raw = find_section("category_id", "category")
    category_match = re.search(r"\b(\d{1,2})\b", category_raw)
    category_id = category_match.group(1) if category_match else "27"

    privacy_raw = find_section("privacy", "visibility").lower()
    privacy = privacy_raw if privacy_raw in {"private", "unlisted", "public"} else "private"

    lang_raw = find_section("captions_language", "language").strip()
    language = normalize_us_language(lang_raw.split()[0] if lang_raw else DEFAULT_LANGUAGE)

    playlist_raw = find_section("playlist")
    playlist = playlist_raw.splitlines()[0].strip() if playlist_raw else ""

    comment_raw = find_section("first comment", "pinned comment", "comment hook")

    return {
        "title": title,
        "description": description,
        "tags": tags,
        "category_id": category_id,
        "privacy": privacy,
        "language": language,
        "playlist": playlist,
        "first_comment": comment_raw,
    }


def resolve_target_playlist(
    explicit_playlist: str | None,
    meta: dict[str, Any],
) -> str | None:
    """Resolve target playlist name from --playlist, _package.md, or tag/topic matching."""
    if explicit_playlist is not None:
        cleaned = explicit_playlist.strip()
        if cleaned.lower() in {"", "none", "skip", "off", "false"}:
            return None
        if cleaned.lower() != "auto":
            return cleaned

    pkg_playlist = str(meta.get("playlist") or "").strip()
    if pkg_playlist and pkg_playlist.lower() not in {"auto", "none"}:
        return pkg_playlist

    haystack = " ".join([
        str(meta.get("title") or ""),
        " ".join(meta.get("tags") or []),
        str(meta.get("description") or "")[:400],
    ]).lower()
    best_title = DEFAULT_PLAYLIST_TITLE
    best_hits = 0
    for pl_title, keywords in PLAYLIST_RULES:
        hits = sum(1 for kw in keywords if kw in haystack)
        if hits > best_hits:
            best_hits = hits
            best_title = pl_title
    return best_title


def build_first_comment_text(explicit_comment: str | None, meta: dict[str, Any]) -> str:
    """Return explicit comment text, parsed _package.md hook, or an auto-generated question."""
    if explicit_comment and explicit_comment.strip():
        return explicit_comment.strip()
    if meta.get("first_comment"):
        return str(meta["first_comment"]).strip()
    title = str(meta.get("title") or "this").strip()
    return (
        f"Curiosity question for you after watching \"{title}\": "
        "Which part of your daily routine triggers this pattern the fastest—and what are you testing first?"
    )


def _decode_json_env(var_name: str) -> dict[str, Any] | None:
    """Load JSON (or base64-encoded JSON) from an environment variable if set."""
    raw = os.environ.get(var_name, "").strip()
    if not raw:
        return None
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        import base64
        decoded = base64.b64decode(raw).decode("utf-8")
        return json.loads(decoded)


def get_credentials(client_secrets: Path, token_path: Path, auth_mode: str = "auto") -> Credentials:
    """Authenticate via OAuth 2.0 using local files or Codespaces env secrets, caching refreshed tokens."""
    client_config: dict[str, Any] | None = None
    if not client_secrets.exists():
        client_config = _decode_json_env("YOUTUBE_CLIENT_SECRETS_JSON")
        if not client_config:
            raise FileNotFoundError(
                f"OAuth client secrets not found at {client_secrets} and YOUTUBE_CLIENT_SECRETS_JSON is unset. "
                "Save your Desktop OAuth client JSON locally or set YOUTUBE_CLIENT_SECRETS_JSON."
            )

    creds: Credentials | None = None
    if token_path.exists():
        creds = Credentials.from_authorized_user_file(str(token_path), SCOPES)
    else:
        env_token = _decode_json_env("YOUTUBE_TOKEN_JSON")
        if env_token:
            creds = Credentials.from_authorized_user_info(env_token, SCOPES)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            if client_secrets.exists():
                flow = InstalledAppFlow.from_client_secrets_file(str(client_secrets), SCOPES)
            else:
                flow = InstalledAppFlow.from_client_config(client_config, SCOPES)
            if auth_mode == "console":
                auth_url, _ = flow.authorization_url(prompt="consent", access_type="offline")
                print(f"Open this URL in your browser to authorize:\n{auth_url}\n", flush=True)
                code = input("Paste the authorization code here: ").strip()
                flow.fetch_token(code=code)
                creds = flow.credentials
            else:
                try:
                    creds = flow.run_local_server(
                        port=0,
                        open_browser=(auth_mode == "local"),
                        prompt="consent",
                        access_type="offline",
                    )
                except Exception:
                    auth_url, _ = flow.authorization_url(prompt="consent", access_type="offline")
                    print(f"Local callback unavailable. Open this URL in your browser:\n{auth_url}\n", flush=True)
                    code = input("Paste the authorization code here: ").strip()
                    flow.fetch_token(code=code)
                    creds = flow.credentials

        try:
            token_path.parent.mkdir(parents=True, exist_ok=True)
            token_path.write_text(creds.to_json(), encoding="utf-8")
        except OSError as exc:
            print(f"Note: unable to persist refreshed token to {token_path}: {exc}", file=sys.stderr, flush=True)

    return creds


def _is_already_exists_error(err: HttpError) -> bool:
    """Return True when an HttpError represents HTTP 409 / alreadyExists or duplicate playlist item."""
    resp = getattr(err, "resp", None)
    status = getattr(resp, "status", None)
    if status is None:
        status = getattr(err, "status_code", None)
    try:
        status_int = int(status) if status is not None else None
    except (TypeError, ValueError):
        status_int = None

    details = f"{getattr(err, 'reason', '')} {getattr(err, 'error_details', '')}".lower()
    if status_int == 409:
        return True
    if status_int == 400 and "videoalreadyinplaylist" in details:
        return True
    if status_int is not None:
        return False

    return "alreadyexists" in details or "videoalreadyinplaylist" in details


def find_existing_playlist(youtube: Any, playlist_name_or_id: str) -> tuple[str | None, str]:
    """List channel playlists and match by ID or case-insensitive title."""
    target_query = playlist_name_or_id.strip()
    target_lower = target_query.lower()
    page_token: str | None = None

    while True:
        list_kwargs: dict[str, Any] = {
            "part": "snippet",
            "mine": True,
            "maxResults": 50,
        }
        if page_token:
            list_kwargs["pageToken"] = page_token
        resp = youtube.playlists().list(**list_kwargs).execute()
        for item in resp.get("items") or []:
            pid = str(item.get("id") or "").strip()
            snippet = item.get("snippet") or {}
            ptitle = str(snippet.get("title") or "")
            localized_title = str((snippet.get("localized") or {}).get("title") or "")
            if (
                (pid and pid == target_query)
                or ptitle.strip().lower() == target_lower
                or (localized_title and localized_title.strip().lower() == target_lower)
            ):
                return pid, (ptitle or localized_title or target_query)
        page_token = resp.get("nextPageToken")
        if not page_token:
            break

    return None, playlist_name_or_id


def ensure_playlist_and_link(youtube: Any, playlist_name_or_id: str, video_id: str) -> dict[str, Any]:
    """Find or create a YouTube playlist for the authenticated channel and add video_id to it."""
    target_id, target_title = find_existing_playlist(youtube, playlist_name_or_id)
    created = False

    if target_id:
        print(f"Reusing existing playlist: {target_title} ({target_id})", flush=True)
    else:
        clean_title = playlist_name_or_id.strip() or playlist_name_or_id
        try:
            created_resp = youtube.playlists().insert(
                part="snippet,status",
                body={
                    "snippet": {
                        "title": clean_title,
                        "description": f"{clean_title} explainers on The Curiosity Catalogue.",
                        "defaultLanguage": DEFAULT_LANGUAGE,
                    },
                    "status": {"privacyStatus": "public"},
                },
            ).execute()
            target_id = created_resp["id"]
            target_title = created_resp.get("snippet", {}).get("title", clean_title)
            created = True
            print(f"Created playlist: {target_title} ({target_id})", flush=True)
        except HttpError as err:
            if not _is_already_exists_error(err):
                raise
            print(
                f"Playlist '{clean_title}' already exists (409 alreadyExists); fetching existing playlist ID...",
                flush=True,
            )
            target_id, target_title = find_existing_playlist(youtube, playlist_name_or_id)
            if not target_id:
                print(
                    f"Warning: could not resolve existing playlist ID for '{clean_title}' after 409 alreadyExists; skipping playlist link.",
                    file=sys.stderr,
                    flush=True,
                )
                return {
                    "playlist_id": None,
                    "playlist_title": clean_title,
                    "created": False,
                    "status": "unresolved_conflict",
                }
            print(f"Resolved existing playlist after 409: {target_title} ({target_id})", flush=True)

    already_in_playlist = False
    try:
        youtube.playlistItems().insert(
            part="snippet",
            body={
                "snippet": {
                    "playlistId": target_id,
                    "resourceId": {
                        "kind": "youtube#video",
                        "videoId": video_id,
                    },
                }
            },
        ).execute()
    except HttpError as err:
        if not _is_already_exists_error(err):
            raise
        already_in_playlist = True
        print(
            f"Video {video_id} already in playlist '{target_title}' ({target_id}); skipping duplicate insert.",
            flush=True,
        )
    else:
        print(f"Linked video {video_id} to playlist '{target_title}' ({target_id})", flush=True)

    return {
        "playlist_id": target_id,
        "playlist_title": target_title,
        "created": created,
        "status": "already_linked" if already_in_playlist else "linked",
    }


def post_first_comment(youtube: Any, video_id: str, comment_text: str) -> dict[str, Any]:
    """Post a top-level discussion comment hook via commentThreads().insert."""
    pin_note = "Pinning takes 1 click in YouTube Studio (YouTube Data API v3 does not expose comment pinning)."
    resp = youtube.commentThreads().insert(
        part="snippet",
        body={
            "snippet": {
                "videoId": video_id,
                "topLevelComment": {
                    "snippet": {
                        "textOriginal": comment_text,
                    }
                },
            }
        },
    ).execute()
    comment_id = resp.get("id", "")
    print(f"Posted first comment ({comment_id}) on video {video_id}", flush=True)
    print(f"Note: {pin_note}", flush=True)
    return {
        "status": "posted",
        "comment_id": comment_id,
        "text": comment_text,
        "pin_note": pin_note,
    }


def verify_uploaded_video(youtube: Any, video_id: str, expect_scheduled: bool = False) -> dict[str, Any]:
    """Verify via videos().list(part='status') that the video exists and is scheduled/live."""
    resp = youtube.videos().list(part="status", id=video_id).execute()
    items = resp.get("items") or []
    if not items:
        raise RuntimeError(f"Upload verification failed: video '{video_id}' not found on YouTube.")

    status = items[0].get("status") or {}
    upload_status = status.get("uploadStatus", "")
    privacy_status = status.get("privacyStatus", "")
    publish_at = status.get("publishAt", "")

    if upload_status in {"deleted", "failed", "rejected"}:
        raise RuntimeError(
            f"Upload verification failed for '{video_id}': uploadStatus={upload_status} "
            f"(reason={status.get('failureReason') or status.get('rejectionReason') or 'unknown'})."
        )
    if expect_scheduled and not publish_at:
        raise RuntimeError(f"Upload verification failed: '{video_id}' missing expected scheduled publishAt.")
    if privacy_status not in {"public", "unlisted", "private"}:
        raise RuntimeError(f"Upload verification failed: unexpected privacyStatus={privacy_status!r}.")

    verified = {
        "verified": True,
        "video_id": video_id,
        "uploadStatus": upload_status,
        "privacyStatus": privacy_status,
        "publishAt": publish_at or None,
    }
    print(
        f"Verified upload on YouTube: id={video_id} privacy={privacy_status} "
        f"uploadStatus={upload_status}" + (f" publishAt={publish_at}" if publish_at else ""),
        flush=True,
    )
    return verified


def cleanup_heavy_media(
    output_dir: Path,
    slug: str | None,
    video_path: Path | None = None,
) -> dict[str, Any]:
    """Delete heavy MP4/PNG/MP3/WAV render files after verified upload, keeping lightweight deliverables."""
    targets: list[Path] = []
    if video_path and video_path.suffix.lower() == ".mp4":
        targets.append(video_path)
    if slug:
        targets.extend(sorted(output_dir.glob(f"{slug}*.mp4")))
        repo_root = output_dir.parent
        proj_dir = repo_root / "projects" / slug
        if proj_dir.exists():
            patterns = [
                "segments/*.mp4",
                "scenes/*.png",
                "scenes_png/*.png",
                "cache/*.png",
                "frames/*.png",
                "audio/*.mp3",
                "audio/*.wav",
                "*.wav",
                "*.mp4",
            ]
            for pat in patterns:
                targets.extend(sorted(proj_dir.glob(pat)))

    removed: list[str] = []
    freed_bytes = 0
    seen: set[Path] = set()
    for path in targets:
        resolved = path.resolve()
        if resolved in seen or not path.is_file():
            continue
        seen.add(resolved)
        # Safety guard: never remove lightweight deliverables or metadata files.
        name = path.name
        if (
            name.endswith(("_package.md", "_captions.srt", "_qa_grid.png"))
            or "_thumb_" in name
            or name in {"script.json", "storyboard.json", "beats.json", "STYLE_PROFILE.json"}
        ):
            continue
        size = path.stat().st_size
        path.unlink()
        removed.append(str(path))
        freed_bytes += size

    freed_mb = round(freed_bytes / (1024 * 1024), 2)
    print(f"Post-upload cleanup removed {len(removed)} heavy media file(s) ({freed_mb} MB freed).", flush=True)
    return {"removed_count": len(removed), "freed_mb": freed_mb, "removed_sample": removed[:10]}


def get_authenticated_service(client_secrets: Path, token_path: Path, auth_mode: str = "auto") -> Any:
    """Build an authenticated YouTube Data API v3 service client."""
    creds = get_credentials(client_secrets, token_path, auth_mode=auth_mode)
    return build("youtube", "v3", credentials=creds)


def print_connected_channel(youtube: Any) -> dict[str, str]:
    """Query youtube.channels().list(mine=True) and print connected Channel Title and ID."""
    resp = youtube.channels().list(part="snippet", mine=True).execute()
    items = resp.get("items") or []
    if not items:
        raise RuntimeError("Authenticated account has no YouTube channel associated with it.")
    ch = items[0]
    info = {
        "channel_title": ch.get("snippet", {}).get("title", ""),
        "channel_id": ch.get("id", ""),
    }
    print(f"Connected Channel Title: {info['channel_title']}", flush=True)
    print(f"Connected Channel ID:    {info['channel_id']}", flush=True)
    return info


def execute_resumable_upload(request: Any) -> dict[str, Any]:
    """Execute a resumable YouTube upload with exponential backoff on transient errors."""
    response = None
    retry = 0
    while response is None:
        try:
            status, response = request.next_chunk()
            if status:
                print(f"Upload progress: {int(status.progress() * 100)}%", flush=True)
        except HttpError as err:
            if err.resp.status not in RETRIABLE_STATUS_CODES:
                raise
            retry += 1
            if retry > MAX_RETRIES:
                raise
            wait = random.uniform(1.0, 2.0 ** retry)
            print(f"Transient HTTP {err.resp.status}; retrying in {wait:.1f}s...", flush=True)
            time.sleep(wait)
        except RETRIABLE_EXCEPTIONS as err:
            retry += 1
            if retry > MAX_RETRIES:
                raise
            wait = random.uniform(1.0, 2.0 ** retry)
            print(f"Network error ({err}); retrying in {wait:.1f}s...", flush=True)
            time.sleep(wait)
    return response


def resolve_assets(args: argparse.Namespace) -> dict[str, Path | None]:
    """Resolve video, thumbnail, captions, package, and metadata.json paths from --slug or explicit args."""
    out_dir = args.output_dir
    slug = args.slug
    video = args.video or (out_dir / f"{slug}_final.mp4" if slug else None)
    thumb = args.thumbnail or (
        (out_dir / f"{slug}_thumb_A.png")
        if (slug and (out_dir / f"{slug}_thumb_A.png").exists())
        else (out_dir / f"{slug}_thumbnail.png" if slug else None)
    )
    captions = args.captions or (out_dir / f"{slug}_captions.srt" if slug else None)
    package = args.package or (out_dir / f"{slug}_package.md" if slug else None)
    repo_root = out_dir.parent
    explicit_meta = getattr(args, "metadata", None)
    metadata_path = explicit_meta or (repo_root / "projects" / slug / "metadata.json" if slug else None)

    if not video or not video.exists():
        raise FileNotFoundError(f"Video file not found: {video}")
    return {
        "video": video,
        "thumbnail": thumb if thumb and thumb.exists() else None,
        "captions": captions if captions and captions.exists() else None,
        "package": package if package and package.exists() else None,
        "metadata": metadata_path if metadata_path and metadata_path.exists() else None,
    }


def upload_bundle(args: argparse.Namespace) -> dict[str, Any]:
    """Upload video, thumbnail, captions, and metadata to YouTube."""
    assets = resolve_assets(args)
    meta: dict[str, Any] = {
        "title": "",
        "description": "",
        "tags": [],
        "category_id": "27",
        "privacy": "private",
        "language": DEFAULT_LANGUAGE,
        "playlist": "",
        "first_comment": "",
    }
    if assets["package"]:
        meta.update({k: v for k, v in parse_package_markdown(assets["package"]).items() if v})
    if assets.get("metadata"):
        meta.update({
            k: v
            for k, v in load_project_metadata(assets["metadata"], captions_path=assets["captions"]).items()
            if v
        })

    if args.title:
        meta["title"] = args.title[:100]
    if args.description:
        meta["description"] = args.description
    if args.tags:
        meta["tags"] = [t.strip() for t in args.tags.split(",") if t.strip()]
    meta["tags"] = trim_tags_under_limit(meta["tags"], max_chars=500)
    if args.category_id:
        meta["category_id"] = args.category_id
    if args.privacy:
        meta["privacy"] = args.privacy
    meta["language"] = normalize_us_language(args.language or meta["language"])

    target_playlist = resolve_target_playlist(args.playlist, meta)
    comment_text = build_first_comment_text(args.comment, meta) if args.post_comment else None

    schedule_info: dict[str, Any] | None = None
    if args.schedule is not None:
        schedule_info = resolve_schedule_time(args.schedule)
        print(
            f"Scheduled publishAt: {schedule_info['publish_at_utc']} "
            f"({schedule_info['publish_at_ist']} / {schedule_info['publish_at_est']})",
            flush=True,
        )
        if meta["privacy"] != "private":
            print(
                f"Note: overriding --privacy {meta['privacy']} to 'private' as required by YouTube API for scheduled publishAt.",
                file=sys.stderr,
                flush=True,
            )
        meta["privacy"] = "private"

    if not meta["title"]:
        meta["title"] = (args.slug or assets["video"].stem).replace("_", " ").replace("-", " ").title()[:100]

    status_body: dict[str, Any] = {
        "privacyStatus": meta["privacy"],
        "selfDeclaredMadeForKids": False,
    }
    if schedule_info:
        status_body["publishAt"] = schedule_info["publish_at_utc"]

    # Explicitly lock metadata & audio language to US English without auto-translation localizations.
    body = {
        "snippet": {
            "title": meta["title"],
            "description": meta["description"],
            "tags": meta["tags"],
            "categoryId": meta["category_id"],
            "defaultLanguage": DEFAULT_LANGUAGE,
            "defaultAudioLanguage": DEFAULT_LANGUAGE,
        },
        "status": status_body,
    }

    notify_subscribers = bool(args.notify_subscribers)
    cleanup_enabled = (
        args.cleanup_after_upload
        if args.cleanup_after_upload is not None
        else (os.environ.get("CODESPACES", "").lower() == "true")
    )

    summary = {
        "video": str(assets["video"]),
        "thumbnail": str(assets["thumbnail"]) if assets["thumbnail"] else None,
        "captions": str(assets["captions"]) if assets["captions"] else None,
        "package": str(assets["package"]) if assets["package"] else None,
        "metadata_file": str(assets["metadata"]) if assets.get("metadata") else None,
        "notifySubscribers": notify_subscribers,
        "schedule": schedule_info,
        "playlist": target_playlist,
        "post_comment": bool(args.post_comment),
        "comment_text": comment_text,
        "cleanup_after_upload": cleanup_enabled,
        "metadata": body,
    }

    if args.dry_run:
        print(json.dumps({"dry_run": True, **summary}, indent=2))
        return summary

    youtube = get_authenticated_service(args.client_secrets, args.token, auth_mode=args.auth_mode)
    channel_info = print_connected_channel(youtube)

    media = MediaFileUpload(str(assets["video"]), chunksize=CHUNK_SIZE_BYTES, resumable=True)
    insert_req = youtube.videos().insert(
        part="snippet,status",
        body=body,
        media_body=media,
        notifySubscribers=notify_subscribers,
    )

    mode_desc = (
        f"scheduled {schedule_info['publish_at_utc']} / {schedule_info['publish_at_ist']} ({schedule_info['publish_at_est']})"
        if schedule_info
        else meta["privacy"]
    )
    print(f"Starting resumable upload for {assets['video'].name} ({mode_desc}, notifySubscribers={notify_subscribers})...")
    video_resp = execute_resumable_upload(insert_req)
    video_id = video_resp["id"]
    print(f"Video uploaded: https://www.youtube.com/watch?v={video_id}")

    thumb_status = "skipped"
    if assets["thumbnail"]:
        set_thumbnail(youtube, video_id, assets["thumbnail"])
        thumb_status = "uploaded"

    caption_status = "skipped"
    if assets["captions"]:
        cap_media = MediaFileUpload(str(assets["captions"]), mimetype="application/octet-stream")
        youtube.captions().insert(
            part="snippet",
            body={
                "snippet": {
                    "videoId": video_id,
                    "language": DEFAULT_LANGUAGE,
                    "name": "English",
                    "isDraft": False,
                }
            },
            media_body=cap_media,
        ).execute()
        caption_status = "uploaded"
        print(f"Captions uploaded ({DEFAULT_LANGUAGE}): {assets['captions'].name}")

    playlist_result: dict[str, Any] | str = "skipped"
    if target_playlist:
        playlist_result = ensure_playlist_and_link(youtube, target_playlist, video_id)

    comment_result: dict[str, Any] | str = "skipped"
    if args.post_comment and comment_text:
        if meta["privacy"] == "public":
            comment_result = post_first_comment(youtube, video_id, comment_text)
        else:
            pin_note = "Pinning takes 1 click in YouTube Studio (YouTube Data API v3 does not expose comment pinning)."
            comment_result = {
                "status": "deferred_not_public",
                "reason": "YouTube only accepts comments once video privacyStatus is public. Run --comment-only --video-id " + video_id + " after publish.",
                "pin_note": pin_note,
                "text": comment_text,
            }
            print(
                f"Note: deferred --post-comment because video is '{meta['privacy']}'. "
                f"Run --comment-only --video-id {video_id} once public. ({pin_note})",
                flush=True,
            )

    verification = verify_uploaded_video(youtube, video_id, expect_scheduled=bool(schedule_info))
    cleanup_result: dict[str, Any] | str = "skipped"
    if cleanup_enabled:
        cleanup_result = cleanup_heavy_media(args.output_dir, args.slug, video_path=assets["video"])

    result = {
        **channel_info,
        "video_id": video_id,
        "studio_url": f"https://studio.youtube.com/video/{video_id}/edit",
        "watch_url": f"https://www.youtube.com/watch?v={video_id}",
        "privacy": meta["privacy"],
        "notifySubscribers": notify_subscribers,
        "schedule": schedule_info,
        "defaultLanguage": DEFAULT_LANGUAGE,
        "defaultAudioLanguage": DEFAULT_LANGUAGE,
        "thumbnail": thumb_status,
        "captions": caption_status,
        "playlist": playlist_result,
        "first_comment": comment_result,
        "verification": verification,
        "cleanup": cleanup_result,
    }
    print(json.dumps(result, indent=2))
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Resumable YouTube uploader for Zenn long-form videos.")
    parser.add_argument("--auth-only", action="store_true", help="Authenticate, cache token.json, and print connected channel")
    parser.add_argument("--slug", help="Project slug inside ~/youtube-channel/output/ (<slug>_final.mp4, etc.)")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--video", type=Path, help="Explicit path to MP4 video")
    parser.add_argument("--thumbnail", type=Path, help="Explicit path to PNG thumbnail")
    parser.add_argument("--captions", type=Path, help="Explicit path to SRT captions")
    parser.add_argument("--package", type=Path, help="Explicit path to _package.md")
    parser.add_argument("--metadata", type=Path, help="Explicit path to projects/<slug>/metadata.json")
    parser.add_argument("--title", help="Override video title")
    parser.add_argument("--description", help="Override description")
    parser.add_argument("--tags", help="Comma-separated override tags")
    parser.add_argument("--category-id", help="YouTube numeric category ID (default: 27 Education)")
    parser.add_argument("--privacy", choices=["private", "unlisted", "public"], default="private")
    parser.add_argument(
        "--schedule",
        nargs="?",
        const="auto",
        default=None,
        help=(
            "Schedule publishAt (forces privacyStatus=private). Omit value or pass 'auto' "
            "for the next US peak window (12:00 PM-4:00 PM EST / 10:30 PM-2:30 AM IST), "
            "or pass 'YYYY-MM-DD HH:MM', 'HH:MM', or ISO-8601."
        ),
    )
    parser.add_argument(
        "--notify-subscribers",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Notify subscribers & publish to subscription feed (default: False for first 3 uploads)",
    )
    parser.add_argument(
        "--playlist",
        nargs="?",
        const="auto",
        default="auto",
        help="Target playlist name/ID, 'auto' to match from _package.md tags/category (default), or 'none' to skip",
    )
    parser.add_argument(
        "--post-comment",
        action="store_true",
        help="Post the curiosity-hook discussion question as the first comment once the video is public",
    )
    parser.add_argument("--comment", help="Explicit first-comment hook text (overrides _package.md)")
    parser.add_argument("--comment-only", action="store_true", help="Post first comment on an already-public --video-id")
    parser.add_argument("--video-id", help="Existing YouTube video ID for --comment-only or --playlist linking")
    parser.add_argument("--language", default=DEFAULT_LANGUAGE, help="Default video/captions language code (default: en-US)")
    parser.add_argument(
        "--cleanup-after-upload",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Delete heavy MP4/PNG/MP3/WAV media after YouTube status verification (auto-enabled when CODESPACES=true)",
    )
    parser.add_argument("--client-secrets", type=Path, default=DEFAULT_CLIENT_SECRETS)
    parser.add_argument("--token", "--token-file", dest="token", type=Path, default=DEFAULT_TOKEN_FILE)
    parser.add_argument("--auth-mode", choices=["auto", "local", "console"], default="auto")
    parser.add_argument("--dry-run", action="store_true", help="Parse package and validate files without uploading")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.auth_only:
        youtube = get_authenticated_service(args.client_secrets, args.token, auth_mode=args.auth_mode)
        info = print_connected_channel(youtube)
        print(json.dumps({"authenticated": True, "token_file": str(args.token), **info}, indent=2))
        return

    if args.comment_only:
        if not args.video_id:
            parser.error("--comment-only requires --video-id <ID>.")
        pkg_path = args.package or (args.output_dir / f"{args.slug}_package.md" if args.slug else None)
        meta_path = args.metadata or (args.output_dir.parent / "projects" / args.slug / "metadata.json" if args.slug else None)
        cap_path = args.captions or (args.output_dir / f"{args.slug}_captions.srt" if args.slug else None)
        meta: dict[str, Any] = {"title": args.title or "", "first_comment": ""}
        if pkg_path and pkg_path.exists():
            meta.update({k: v for k, v in parse_package_markdown(pkg_path).items() if v})
        if meta_path and meta_path.exists():
            meta.update({k: v for k, v in load_project_metadata(meta_path, captions_path=cap_path).items() if v})
        txt = build_first_comment_text(args.comment, meta)
        youtube = get_authenticated_service(args.client_secrets, args.token, auth_mode=args.auth_mode)
        res = post_first_comment(youtube, args.video_id, txt)
        print(json.dumps({"video_id": args.video_id, **res}, indent=2))
        return

    if not args.slug and not args.video:
        parser.error("Provide --auth-only, --comment-only --video-id <ID>, --slug <slug>, or --video <path>.")
    upload_bundle(args)


if __name__ == "__main__":
    main()
