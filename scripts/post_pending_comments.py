#!/usr/bin/env python3
"""Automatically post deferred first comments on published Curiosity Catalogue videos.

Since YouTube blocks comments on scheduled/private videos at upload time, this
script runs safely on the daily cron (or manually) to find public channel videos
that match a local projects/<slug>/metadata.json, checks whether the channel owner
has already posted a top-level comment, and posts metadata.json's comment_hook
via upload_youtube.post_first_comment() if none exists yet.

Note: YouTube Data API v3 has no endpoint to pin comments; pinning takes 1 click
in YouTube Studio once the comment is posted.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any

from googleapiclient.errors import HttpError

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import refresh_existing_thumbnails as ret  # noqa: E402
import upload_youtube as uy  # noqa: E402

BASE_DIR = SCRIPT_DIR.parent
DEFAULT_PROJECTS_DIR = BASE_DIR / "projects"
DEFAULT_TOPICS_FILE = BASE_DIR / "topics.json"
DEFAULT_CLIENT_SECRETS = BASE_DIR / "client_secrets.json"
DEFAULT_TOKEN_FILE = BASE_DIR / "token.json"


def _load_metadata_by_slug(projects_dir: Path) -> dict[str, dict[str, Any]]:
    meta_map: dict[str, dict[str, Any]] = {}
    if not projects_dir.exists():
        return meta_map
    for meta_path in sorted(projects_dir.glob("*/metadata.json")):
        slug = meta_path.parent.name
        try:
            raw = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                meta_map[slug] = raw
        except (OSError, json.JSONDecodeError):
            continue
    return meta_map


def _load_video_id_to_slug(topics_file: Path) -> dict[str, str]:
    mapping: dict[str, str] = {}
    if not topics_file.exists():
        return mapping
    try:
        raw = json.loads(topics_file.read_text(encoding="utf-8"))
        for entry in raw.get("topics") or []:
            vid = str(entry.get("video_id") or "").strip()
            slug = str(entry.get("slug") or "").strip()
            if vid and slug:
                mapping[vid] = slug
    except (OSError, json.JSONDecodeError):
        pass
    return mapping


def _has_owner_comment(youtube: Any, video_id: str, owner_channel_id: str, expected_text: str) -> bool:
    """Return True if the channel owner already posted a top-level comment on this video."""
    page_token: str | None = None
    norm_expected = " ".join(expected_text.strip().lower().split())

    while True:
        kwargs: dict[str, Any] = {
            "part": "snippet",
            "videoId": video_id,
            "maxResults": 100,
            "textFormat": "plainText",
        }
        if page_token:
            kwargs["pageToken"] = page_token
        resp = youtube.commentThreads().list(**kwargs).execute()
        for item in resp.get("items") or []:
            top = ((item.get("snippet") or {}).get("topLevelComment") or {}).get("snippet") or {}
            author_id = str((top.get("authorChannelId") or {}).get("value") or "").strip()
            body = " ".join(str(top.get("textDisplay") or top.get("textOriginal") or "").strip().lower().split())
            if owner_channel_id and author_id == owner_channel_id:
                return True
            if norm_expected and body == norm_expected:
                return True
        page_token = resp.get("nextPageToken")
        if not page_token:
            break
    return False


def post_pending_comments(
    youtube: Any,
    *,
    projects_dir: Path = DEFAULT_PROJECTS_DIR,
    topics_file: Path = DEFAULT_TOPICS_FILE,
    video_ids: list[str] | None = None,
    dry_run: bool = False,
) -> list[dict[str, Any]]:
    """Find public channel videos missing their owner first comment and post comment_hook."""
    ch_resp = youtube.channels().list(part="id,snippet,contentDetails", mine=True).execute()
    channels = ch_resp.get("items") or []
    if not channels:
        raise RuntimeError("No YouTube channel found for authenticated credentials.")

    owner_channel_id = str(channels[0].get("id") or "").strip()
    channel_title = str((channels[0].get("snippet") or {}).get("title") or "Unknown Channel")
    uploads_playlist_id = ((channels[0].get("contentDetails") or {}).get("relatedPlaylists") or {}).get("uploads")
    if not uploads_playlist_id:
        raise RuntimeError(f"Could not find uploads playlist for channel '{channel_title}'.")

    meta_by_slug = _load_metadata_by_slug(projects_dir)
    catalog = ret.load_local_project_catalog(projects_dir)
    vid_to_slug = _load_video_id_to_slug(topics_file)
    filter_set = {v.strip() for v in (video_ids or []) if v.strip()}

    # Fetch paginated videos from uploads playlist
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
            privacy = str(status.get("privacyStatus") or "").strip().lower()
            if not vid or title.lower() == "deleted video":
                continue
            videos.append({"video_id": vid, "title": title, "privacy_status": privacy})
        page_token = resp.get("nextPageToken")
        if not page_token:
            break

    print(f"Scanned {len(videos)} video(s) on '{channel_title}' (channel_id={owner_channel_id}).", flush=True)
    results: list[dict[str, Any]] = []

    for v in videos:
        vid = v["video_id"]
        if filter_set and vid not in filter_set:
            continue
        if v["privacy_status"] != "public":
            if filter_set:
                results.append({"video_id": vid, "title": v["title"], "status": "skipped_not_public", "privacy": v["privacy_status"]})
            continue

        slug = vid_to_slug.get(vid)
        if not slug:
            matched = ret._match_local_project(v["title"], catalog)
            slug = matched["slug"] if matched else None
        if not slug or slug not in meta_by_slug:
            continue

        meta = meta_by_slug[slug]
        comment_hook = str(meta.get("comment_hook") or meta.get("first_comment") or meta.get("pinned_comment") or "").strip()
        if not comment_hook:
            continue

        try:
            already = _has_owner_comment(youtube, vid, owner_channel_id, comment_hook)
        except HttpError as err:
            reason = str(getattr(err, "reason", "") or err).lower()
            if "commentsdisabled" in reason or getattr(getattr(err, "resp", None), "status", None) == 403:
                print(f"Skipping {vid} ({slug}): comments unavailable ({err})", file=sys.stderr, flush=True)
                results.append({"video_id": vid, "slug": slug, "title": v["title"], "status": "skipped_comments_disabled"})
                continue
            raise

        if already:
            print(f"SKIP {vid} ({slug}): owner comment already exists.", flush=True)
            results.append({"video_id": vid, "slug": slug, "title": v["title"], "status": "already_commented"})
            continue

        if dry_run:
            print(f"DRY RUN {vid} ({slug}): would post -> {comment_hook!r}", flush=True)
            results.append({"video_id": vid, "slug": slug, "title": v["title"], "status": "dry_run_would_post", "text": comment_hook})
            continue

        post_res = uy.post_first_comment(youtube, vid, comment_hook)
        results.append(
            {
                "video_id": vid,
                "slug": slug,
                "title": v["title"],
                "status": "posted",
                "comment_id": post_res.get("comment_id"),
                "text": comment_hook,
            }
        )

    summary_file = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_file and results:
        lines = [
            "## Post-Publish First Comments",
            "",
            "| Video ID | Slug | Status |",
            "|---|---|---|",
        ]
        for r in results:
            lines.append(f"| `{r['video_id']}` | `{r.get('slug', '-')}` | `{r['status']}` |")
        lines.append("\n_Pinning takes 1 click in YouTube Studio (`⋮` → Pin) because the YouTube Data API v3 does not expose comment pinning._")
        with open(summary_file, "a", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")

    return results


def _build_youtube_client(client_secrets: Path, token_path: Path) -> Any:
    from googleapiclient.discovery import build

    creds = uy.get_credentials(client_secrets, token_path, auth_mode="console")
    return build("youtube", "v3", credentials=creds, cache_discovery=False)


def main() -> int:
    parser = argparse.ArgumentParser(description="Post deferred first comments on published Curiosity Catalogue videos.")
    parser.add_argument("--client-secrets", type=Path, default=DEFAULT_CLIENT_SECRETS)
    parser.add_argument("--token", type=Path, default=DEFAULT_TOKEN_FILE)
    parser.add_argument("--projects-dir", type=Path, default=DEFAULT_PROJECTS_DIR)
    parser.add_argument("--topics-file", type=Path, default=DEFAULT_TOPICS_FILE)
    parser.add_argument("--video-ids", default="", help="Optional comma-separated video IDs to check")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    vid_list = [v.strip() for v in args.video_ids.split(",") if v.strip()] or None
    youtube = _build_youtube_client(args.client_secrets, args.token)
    res = post_pending_comments(
        youtube,
        projects_dir=args.projects_dir,
        topics_file=args.topics_file,
        video_ids=vid_list,
        dry_run=args.dry_run,
    )
    print(json.dumps(res, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
