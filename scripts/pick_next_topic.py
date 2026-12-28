#!/usr/bin/env python3
"""Pick the next unique video topic from topics.json with two-layer duplicate prevention.

Layer 1: Cross-check pending topics against completed/used topics in topics.json.
Layer 2: Fetch ALL existing videos (Public, Unlisted, Private/Scheduled) from the
         authenticated YouTube channel ("The Curiosity Catalogue") via the YouTube
         Data API v3 (channels().list(mine=True) -> uploads playlist -> playlistItems().list()).

If a pending topic matches an existing local or YouTube title/slug (SequenceMatcher >= 0.70
or high keyword overlap), mark it as 'skipped_duplicate' with match details and continue.
If the YouTube API check fails or no unique topics remain, exit cleanly with status 1.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from difflib import SequenceMatcher
import json
import os
from pathlib import Path
import re
import sys
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import upload_youtube  # noqa: E402

BASE_DIR = SCRIPT_DIR.parent
DEFAULT_TOPICS_FILE = BASE_DIR / "topics.json"
DEFAULT_CLIENT_SECRETS = BASE_DIR / "client_secrets.json"
DEFAULT_TOKEN_FILE = BASE_DIR / "token.json"

USED_STATUSES = {"done", "completed", "uploaded", "used", "published"}
PENDING_STATUSES = {"pending", "queued", "todo", ""}
DEFAULT_SIMILARITY_THRESHOLD = 0.70
DEFAULT_KEYWORD_OVERLAP_THRESHOLD = 0.75
DEFAULT_JACCARD_THRESHOLD = 0.60
MAX_TOPIC_ATTEMPTS = 3  # quarantine (status="failed") after this many failed cloud renders

# Common filler/framing words stripped during semantic-ish duplicate comparison so
# generic phrasing like "Why You..." doesn't create false positives between unrelated
# topics while reworded repeats still score very high.
STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "to", "of", "in", "on", "at", "for", "with", "by", "from", "into", "about",
    "that", "this", "these", "those", "it", "its", "and", "or", "but", "as",
    "if", "so", "than", "too", "very", "just", "actually", "literally", "really",
    "ever", "still", "always", "never", "even", "only", "do", "does", "did",
    "have", "has", "had", "can", "could", "will", "would", "should", "may",
    "you", "your", "yourself", "yours", "we", "our", "us", "i", "my", "me",
    "they", "their", "them", "someone", "something", "people", "things", "thing",
    "how", "what", "when", "where", "who", "why", "here", "there", "more", "most",
    "video", "explained", "truth", "secret", "reason", "reasons", "science",
}


def clean_text(text: str) -> str:
    """Lowercase text and strip punctuation/underscores/hyphens into single spaces."""
    lowered = text.lower().replace("'", "").replace("\u2019", "")
    lowered = re.sub(r"[^a-z0-9]+", " ", lowered)
    return re.sub(r"\s+", " ", lowered).strip()


def normalize_text(text: str) -> str:
    """Normalize text for comparison: lowercase, strip punctuation and filler words."""
    tokens = [tok for tok in clean_text(text).split() if tok not in STOP_WORDS and len(tok) > 1]
    return " ".join(tokens)


def extract_keywords(text: str) -> set[str]:
    """Return meaningful keyword tokens for overlap checks."""
    norm = normalize_text(text)
    if norm:
        return set(norm.split())
    return {tok for tok in clean_text(text).split() if len(tok) > 1}


def compute_similarity(
    candidate_text: str,
    existing_text: str,
    *,
    similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
    overlap_threshold: float = DEFAULT_KEYWORD_OVERLAP_THRESHOLD,
    jaccard_threshold: float = DEFAULT_JACCARD_THRESHOLD,
) -> dict[str, Any]:
    """Compare two topic titles/slugs using SequenceMatcher and keyword overlap."""
    cand_clean = clean_text(candidate_text)
    exist_clean = clean_text(existing_text)
    cand_norm = normalize_text(candidate_text)
    exist_norm = normalize_text(existing_text)
    cand_kw = extract_keywords(candidate_text)
    exist_kw = extract_keywords(existing_text)

    if not cand_clean or not exist_clean:
        return {"is_duplicate": False, "score": 0.0, "reason": "empty"}

    if cand_clean == exist_clean:
        return {"is_duplicate": True, "score": 1.0, "reason": "exact_match"}

    seq_clean = SequenceMatcher(None, cand_clean, exist_clean).ratio()
    seq_norm = SequenceMatcher(None, cand_norm, exist_norm).ratio() if (cand_norm and exist_norm) else 0.0

    overlap = len(cand_kw & exist_kw)
    min_kw = min(len(cand_kw), len(exist_kw))
    union_kw = len(cand_kw | exist_kw)
    containment = (overlap / float(min_kw)) if min_kw > 0 else 0.0
    jaccard = (overlap / float(union_kw)) if union_kw > 0 else 0.0

    # Require >= 2 shared keywords for overlap-based matches so one common word (e.g., "brain")
    # doesn't falsely flag distinct videos.
    keyword_hit = (
        (overlap >= 2 and min_kw >= 2 and containment >= overlap_threshold)
        or (overlap >= 2 and jaccard >= jaccard_threshold)
    )
    best_seq = max(seq_clean, seq_norm)
    best_score = max(best_seq, jaccard, containment if overlap >= 2 else 0.0)

    is_dup = False
    reason = "unique"
    if seq_norm >= similarity_threshold and (len(cand_kw) >= 2 and len(exist_kw) >= 2):
        is_dup = True
        reason = f"normalized_similarity({seq_norm:.2f}>={similarity_threshold:.2f})"
    elif seq_clean >= similarity_threshold and (overlap >= 2 or min_kw <= 1):
        is_dup = True
        reason = f"title_similarity({seq_clean:.2f}>={similarity_threshold:.2f})"
    elif keyword_hit:
        is_dup = True
        reason = f"keyword_overlap({overlap}/{min_kw} cont={containment:.2f} jacc={jaccard:.2f})"

    return {
        "is_duplicate": is_dup,
        "score": round(best_score, 4),
        "seq_clean": round(seq_clean, 4),
        "seq_norm": round(seq_norm, 4),
        "containment": round(containment, 4),
        "jaccard": round(jaccard, 4),
        "shared_keywords": sorted(cand_kw & exist_kw),
        "reason": reason,
    }


def check_candidate_against_existing(
    candidate: dict[str, Any],
    existing_items: list[dict[str, Any]],
    *,
    similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
    overlap_threshold: float = DEFAULT_KEYWORD_OVERLAP_THRESHOLD,
    jaccard_threshold: float = DEFAULT_JACCARD_THRESHOLD,
) -> dict[str, Any] | None:
    """Return the strongest duplicate match dict if candidate collides with any existing item."""
    cand_slug = str(candidate.get("slug") or "").strip()
    cand_title = str(candidate.get("title") or cand_slug.replace("-", " ")).strip()
    cand_slug_text = cand_slug.replace("-", " ").replace("_", " ")

    best_match: dict[str, Any] | None = None
    for item in existing_items:
        ex_slug = str(item.get("slug") or "").strip()
        ex_title = str(item.get("title") or ex_slug.replace("-", " ")).strip()
        ex_slug_text = ex_slug.replace("-", " ").replace("_", " ")

        # Exact slug collision is always a duplicate.
        if cand_slug and ex_slug and cand_slug.lower() == ex_slug.lower():
            match = {
                "source": item.get("source", "local_queue"),
                "matched_title": ex_title,
                "matched_video_id": item.get("video_id"),
                "matched_slug": ex_slug,
                "similarity": 1.0,
                "reason": "exact_slug_match",
            }
            return match

        pairs = [
            (cand_title, ex_title),
            (cand_slug_text, ex_title),
        ]
        if ex_slug_text:
            pairs.append((cand_title, ex_slug_text))
            pairs.append((cand_slug_text, ex_slug_text))

        for left, right in pairs:
            if not left or not right:
                continue
            res = compute_similarity(
                left,
                right,
                similarity_threshold=similarity_threshold,
                overlap_threshold=overlap_threshold,
                jaccard_threshold=jaccard_threshold,
            )
            if res["is_duplicate"]:
                if best_match is None or res["score"] > best_match["similarity"]:
                    best_match = {
                        "source": item.get("source", "youtube_channel"),
                        "matched_title": ex_title,
                        "matched_video_id": item.get("video_id"),
                        "matched_slug": ex_slug or None,
                        "similarity": res["score"],
                        "reason": res["reason"],
                    }
    return best_match


def fetch_channel_videos(youtube: Any) -> list[dict[str, Any]]:
    """Fetch ALL videos (public, unlisted, private/scheduled) from the authenticated channel's uploads playlist."""
    ch_resp = youtube.channels().list(part="id,snippet,contentDetails", mine=True).execute()
    channels = ch_resp.get("items") or []
    if not channels:
        raise RuntimeError("No YouTube channel found for the authenticated OAuth credentials (channels().list mine=True returned empty).")

    channel = channels[0]
    channel_title = (channel.get("snippet") or {}).get("title", "Unknown Channel")
    uploads_playlist_id = ((channel.get("contentDetails") or {}).get("relatedPlaylists") or {}).get("uploads")
    if not uploads_playlist_id:
        raise RuntimeError(f"Could not find uploads playlist ID for channel '{channel_title}'.")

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
            title = str(snippet.get("title") or "").strip()
            vid = str(content.get("videoId") or (snippet.get("resourceId") or {}).get("videoId") or "").strip()
            if not title or title.lower() in {"deleted video", "private video"}:
                # Private videos uploaded by the authenticated owner still include real titles;
                # skip placeholders for deleted items only.
                if title.lower() == "deleted video":
                    continue
            videos.append(
                {
                    "source": "youtube_channel",
                    "video_id": vid or None,
                    "title": title,
                    "privacy_status": status.get("privacyStatus"),
                }
            )
        page_token = resp.get("nextPageToken")
        if not page_token:
            break

    print(
        f"Fetched {len(videos)} existing video(s) from YouTube channel '{channel_title}' (uploads={uploads_playlist_id}).",
        flush=True,
    )
    return videos


def load_topics_queue(topics_path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if not topics_path.exists():
        raise FileNotFoundError(f"Topics queue file not found: {topics_path}")
    raw = json.loads(topics_path.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        data: dict[str, Any] = {"channel": "The Curiosity Catalogue", "topics": raw}
        return data, data["topics"]
    if isinstance(raw, dict) and isinstance(raw.get("topics"), list):
        return raw, raw["topics"]
    raise ValueError(f"Invalid topics queue format in {topics_path}; expected object with 'topics' list.")


def save_topics_queue(topics_path: Path, data: dict[str, Any]) -> None:
    topics_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def select_next_unique_topic(
    topics: list[dict[str, Any]],
    youtube_videos: list[dict[str, Any]],
    *,
    similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
    overlap_threshold: float = DEFAULT_KEYWORD_OVERLAP_THRESHOLD,
    jaccard_threshold: float = DEFAULT_JACCARD_THRESHOLD,
    now_iso: str | None = None,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]], bool]:
    """Return (selected_topic_or_none, skipped_duplicates, queue_modified)."""
    timestamp = now_iso or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    # Layer 1: completed / used topics in local topics.json
    reference_items: list[dict[str, Any]] = []
    for entry in topics:
        status = str(entry.get("status") or "").strip().lower()
        if status in USED_STATUSES:
            reference_items.append(
                {
                    "source": "local_queue",
                    "slug": str(entry.get("slug") or "").strip(),
                    "title": str(entry.get("title") or "").strip(),
                    "video_id": entry.get("video_id"),
                }
            )

    # Layer 2: all live YouTube channel videos (public, unlisted, private/scheduled)
    reference_items.extend(youtube_videos)

    skipped: list[dict[str, Any]] = []
    modified = False

    for entry in topics:
        status = str(entry.get("status") or "").strip().lower()
        if status not in PENDING_STATUSES:
            continue

        # Retry cap: quarantine topics that already burned MAX_TOPIC_ATTEMPTS renders
        # (e.g. the 2026-12-26/27 thumbnail-gate loop) so the queue keeps moving.
        try:
            attempts = int(entry.get("attempts") or 0)
        except (TypeError, ValueError):
            attempts = 0
        if attempts >= MAX_TOPIC_ATTEMPTS:
            entry["status"] = "failed"
            entry.setdefault("failed_at", timestamp)
            entry["failure_reason"] = f"{attempts} failed render attempts (cap {MAX_TOPIC_ATTEMPTS})"
            modified = True
            skipped.append({"slug": entry.get("slug"), "title": entry.get("title"), "source": "retry_cap", "matched_title": "", "matched_video_id": None, "similarity": 0.0, "reason": "retry_cap"})
            print(
                f"QUARANTINED: '{entry.get('slug')}' exceeded {MAX_TOPIC_ATTEMPTS} attempts; marked failed.",
                file=sys.stderr,
                flush=True,
            )
            continue

        match = check_candidate_against_existing(
            entry,
            reference_items,
            similarity_threshold=similarity_threshold,
            overlap_threshold=overlap_threshold,
            jaccard_threshold=jaccard_threshold,
        )
        if match is not None:
            entry["status"] = "skipped_duplicate"
            entry["skipped_at"] = timestamp
            entry["duplicate_source"] = match["source"]
            entry["matched_title"] = match["matched_title"]
            entry["matched_video_id"] = match["matched_video_id"]
            entry["similarity"] = match["similarity"]
            entry["match_reason"] = match["reason"]
            modified = True
            skipped.append({"slug": entry.get("slug"), "title": entry.get("title"), **match})
            print(
                f"SKIPPED DUPLICATE: '{entry.get('slug')}' ({entry.get('title')!r}) "
                f"matched [{match['source']}] {match['matched_title']!r} "
                f"(video_id={match['matched_video_id']}, score={match['similarity']:.2f}, reason={match['reason']})",
                file=sys.stderr,
                flush=True,
            )
            continue

        return entry, skipped, modified

    return None, skipped, modified


def mark_topic_done(
    topics_path: Path,
    slug: str,
    *,
    video_id: str | None = None,
    completed_date: str | None = None,
) -> dict[str, Any] | None:
    """Mark a topic as done in topics.json (with date & YouTube video ID) and persist."""
    data, topics = load_topics_queue(topics_path)
    date_str = completed_date or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    for entry in topics:
        if str(entry.get("slug") or "").strip() == slug.strip():
            entry["status"] = "done"
            entry["completed_at"] = date_str
            if video_id:
                entry["video_id"] = video_id
            save_topics_queue(topics_path, data)
            print(f"Marked topic '{slug}' as done (date={date_str}, video_id={video_id or 'N/A'}) in {topics_path}.", flush=True)
            return entry

    print(f"Note: slug '{slug}' not found in {topics_path}; queue unchanged.", flush=True)
    return None


def record_topic_attempt(
    topics_path: Path,
    slug: str,
    *,
    error: str | None = None,
    max_attempts: int = MAX_TOPIC_ATTEMPTS,
) -> dict[str, Any] | None:
    """Increment a topic's failed-render attempt counter; quarantine at the cap."""
    data, topics = load_topics_queue(topics_path)
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    for entry in topics:
        if str(entry.get("slug") or "").strip() == slug.strip():
            try:
                attempts = int(entry.get("attempts") or 0) + 1
            except (TypeError, ValueError):
                attempts = 1
            entry["attempts"] = attempts
            entry["last_attempt_at"] = timestamp
            if error:
                entry["last_error"] = str(error)[:300]
            if attempts >= max_attempts and str(entry.get("status") or "").strip().lower() in PENDING_STATUSES:
                entry["status"] = "failed"
                entry["failed_at"] = timestamp
                entry["failure_reason"] = f"{attempts} failed render attempts (cap {max_attempts})"
            save_topics_queue(topics_path, data)
            print(
                f"Recorded failed attempt {attempts}/{max_attempts} for '{slug}' "
                f"(status={entry.get('status')}) in {topics_path}.",
                flush=True,
            )
            return entry
    print(f"Note: slug '{slug}' not found in {topics_path}; queue unchanged.", flush=True)
    return None


def _write_github_outputs(outputs: dict[str, str], gh_output_path: str | None) -> None:
    if not gh_output_path:
        return
    with open(gh_output_path, "a", encoding="utf-8") as fh:
        for key, value in outputs.items():
            clean_val = str(value).replace("\r", " ").replace("\n", " ")
            fh.write(f"{key}={clean_val}\n")


def _build_youtube_client(client_secrets: Path, token_path: Path) -> Any:
    from googleapiclient.discovery import build

    creds = upload_youtube.get_credentials(client_secrets, token_path, auth_mode="console")
    return build("youtube", "v3", credentials=creds, cache_discovery=False)


def cmd_pick(args: argparse.Namespace) -> int:
    data, topics = load_topics_queue(args.topics_file)

    try:
        youtube = _build_youtube_client(args.client_secrets, args.token)
        youtube_videos = fetch_channel_videos(youtube)
    except Exception as exc:
        print(
            f"ERROR: Failed to fetch existing videos from YouTube API for duplicate check: {exc}. "
            "Aborting cleanly so we never accidentally upload a duplicate.",
            file=sys.stderr,
            flush=True,
        )
        return 1

    selected, skipped, modified = select_next_unique_topic(
        topics,
        youtube_videos,
        similarity_threshold=args.similarity_threshold,
    )
    if modified:
        save_topics_queue(args.topics_file, data)
        print(f"Saved {len(skipped)} skipped_duplicate update(s) to {args.topics_file}.", flush=True)

    if selected is None:
        print(
            "ERROR: No unique pending topics remain in topics.json after two-layer duplicate check.",
            file=sys.stderr,
            flush=True,
        )
        return 1

    slug = str(selected.get("slug") or "").strip()
    title = str(selected.get("title") or "").strip()
    hook = str(selected.get("hook") or "").strip()
    thumb_hook = str(selected.get("thumbnail_hook") or "").strip()

    gh_out = args.github_output or os.environ.get("GITHUB_OUTPUT")
    _write_github_outputs(
        {
            "slug": slug,
            "title": title,
            "hook": hook,
            "thumbnail_hook": thumb_hook,
            "skipped_count": str(len(skipped)),
        },
        gh_out,
    )

    payload = {
        "slug": slug,
        "title": title,
        "hook": hook,
        "thumbnail_hook": thumb_hook,
        "skipped_duplicates": skipped,
        "youtube_videos_checked": len(youtube_videos),
    }
    print(json.dumps(payload, indent=2), flush=True)
    return 0


def cmd_mark_done(args: argparse.Namespace) -> int:
    mark_topic_done(
        args.topics_file,
        args.slug,
        video_id=args.video_id,
        completed_date=args.date,
    )
    return 0


def cmd_record_attempt(args: argparse.Namespace) -> int:
    record_topic_attempt(args.topics_file, args.slug, error=args.error)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Select next unique YouTube topic from topics.json or mark a topic completed."
    )
    sub = parser.add_subparsers(dest="command")

    p_pick = sub.add_parser("pick", help="Cross-check local queue + live YouTube channel and pick next unique topic")
    p_pick.add_argument("--topics-file", type=Path, default=DEFAULT_TOPICS_FILE)
    p_pick.add_argument("--client-secrets", type=Path, default=DEFAULT_CLIENT_SECRETS)
    p_pick.add_argument("--token", type=Path, default=DEFAULT_TOKEN_FILE)
    p_pick.add_argument("--similarity-threshold", type=float, default=DEFAULT_SIMILARITY_THRESHOLD)
    p_pick.add_argument("--github-output", default=None, help="Override GITHUB_OUTPUT file path")

    p_done = sub.add_parser("mark-done", help="Mark a topic slug as done in topics.json")
    p_done.add_argument("--slug", required=True)
    p_done.add_argument("--video-id", default=None)
    p_done.add_argument("--date", default=None, help="YYYY-MM-DD (default: today UTC)")
    p_done.add_argument("--topics-file", type=Path, default=DEFAULT_TOPICS_FILE)

    p_attempt = sub.add_parser("record-attempt", help="Record a failed render attempt for a topic slug (quarantines at cap)")
    p_attempt.add_argument("--slug", required=True)
    p_attempt.add_argument("--error", default=None, help="Short failure description stored as last_error")
    p_attempt.add_argument("--topics-file", type=Path, default=DEFAULT_TOPICS_FILE)

    return parser


def main() -> int:
    raw_argv = sys.argv[1:]
    # Default to 'pick' when invoked with no subcommand (e.g., `python scripts/pick_next_topic.py`).
    if not raw_argv or (raw_argv[0].startswith("-") and raw_argv[0] not in {"-h", "--help"}):
        raw_argv = ["pick", *raw_argv]
    parser = build_parser()
    args = parser.parse_args(raw_argv)
    if args.command == "mark-done":
        return cmd_mark_done(args)
    if args.command == "record-attempt":
        return cmd_record_attempt(args)
    return cmd_pick(args)


if __name__ == "__main__":
    raise SystemExit(main())
