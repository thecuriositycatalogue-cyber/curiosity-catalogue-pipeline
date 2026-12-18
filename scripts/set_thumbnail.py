#!/usr/bin/env python3
"""Reusable YouTube Data API v3 thumbnail uploader using Zenn OAuth credentials."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

from googleapiclient.http import MediaFileUpload

SCRIPT_DIR = Path(__file__).resolve().parent
BASE_DIR = SCRIPT_DIR.parent
DEFAULT_CLIENT_SECRETS = BASE_DIR / "client_secrets.json"
DEFAULT_TOKEN_FILE = BASE_DIR / "token.json"


def _guess_mimetype(thumbnail_path: Path) -> str:
    ext = thumbnail_path.suffix.lower()
    if ext in {".jpg", ".jpeg"}:
        return "image/jpeg"
    if ext == ".webp":
        return "image/webp"
    return "image/png"


def find_channel_video_by_title(youtube: Any, title_query: str) -> dict[str, Any] | None:
    """Search the authenticated channel's uploads playlist for a video matching title_query."""
    ch_resp = youtube.channels().list(part="contentDetails", mine=True).execute()
    channels = ch_resp.get("items") or []
    if not channels:
        raise RuntimeError("Authenticated account has no YouTube channel associated with it.")

    uploads_id = channels[0].get("contentDetails", {}).get("relatedPlaylists", {}).get("uploads")
    if not uploads_id:
        return None

    target_lower = title_query.strip().lower()
    exact_match: dict[str, Any] | None = None
    partial_match: dict[str, Any] | None = None
    page_token: str | None = None

    while True:
        list_kwargs: dict[str, Any] = {
            "part": "snippet,status",
            "playlistId": uploads_id,
            "maxResults": 50,
        }
        if page_token:
            list_kwargs["pageToken"] = page_token
        resp = youtube.playlistItems().list(**list_kwargs).execute()
        for item in resp.get("items") or []:
            snippet = item.get("snippet") or {}
            status = item.get("status") or {}
            vid = str(snippet.get("resourceId", {}).get("videoId") or "")
            title = str(snippet.get("title") or "")
            if not vid:
                continue
            cand = {
                "video_id": vid,
                "title": title,
                "privacyStatus": status.get("privacyStatus", ""),
                "publishedAt": snippet.get("publishedAt", ""),
            }
            if title.strip().lower() == target_lower:
                exact_match = cand
                break
            if partial_match is None and target_lower in title.strip().lower():
                partial_match = cand
        if exact_match:
            return exact_match
        page_token = resp.get("nextPageToken")
        if not page_token:
            break

    return partial_match


def verify_video_thumbnail(youtube: Any, video_id: str) -> dict[str, Any]:
    """Query videos().list(part='snippet,status') to confirm video state and thumbnail URLs."""
    resp = youtube.videos().list(part="snippet,status", id=video_id).execute()
    items = resp.get("items") or []
    if not items:
        raise RuntimeError(f"Video '{video_id}' not found on YouTube.")
    item = items[0]
    snippet = item.get("snippet") or {}
    status = item.get("status") or {}
    thumbs = snippet.get("thumbnails") or {}
    return {
        "video_id": video_id,
        "title": snippet.get("title", ""),
        "privacyStatus": status.get("privacyStatus", ""),
        "publishAt": status.get("publishAt"),
        "thumbnails": {k: v.get("url") for k, v in thumbs.items() if isinstance(v, dict)},
    }


def set_thumbnail(
    youtube: Any,
    video_id: str,
    thumbnail_path: Path | str | None = None,
    verify: bool = False,
    *,
    image_path: Path | str | None = None,
) -> dict[str, Any]:
    """Upload a custom thumbnail image to a YouTube video via thumbnails().set.

    Accepts either positional/keyword ``thumbnail_path`` or keyword ``image_path``
    so callers across scripts and pipelines share one helper.
    """
    target = thumbnail_path if thumbnail_path is not None else image_path
    if target is None:
        raise ValueError("Provide thumbnail_path (or image_path) to set_thumbnail().")
    resolved_path = Path(target)
    if not resolved_path.exists():
        raise FileNotFoundError(f"Thumbnail file not found: {resolved_path}")

    media = MediaFileUpload(str(resolved_path), mimetype=_guess_mimetype(resolved_path))
    resp = youtube.thumbnails().set(videoId=video_id, media_body=media).execute()
    print(f"Thumbnail attached: {resolved_path.name} (video={video_id})", flush=True)

    result: dict[str, Any] = {
        "video_id": video_id,
        "thumbnail": str(resolved_path),
        "status": "uploaded",
        "api_items": resp.get("items") or [],
    }
    if verify:
        result["verification"] = verify_video_thumbnail(youtube, video_id)
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Set a custom YouTube video thumbnail via YouTube Data API v3.")
    parser.add_argument("--video-id", help="Target YouTube video ID")
    parser.add_argument("--find-title", help="Find target video ID on connected channel by title (exact or substring)")
    parser.add_argument("--thumbnail", type=Path, required=True, help="Path to thumbnail image (.png/.jpg/.webp)")
    parser.add_argument("--verify", action=argparse.BooleanOptionalAction, default=True, help="Verify live video metadata after upload")
    parser.add_argument("--client-secrets", type=Path, default=DEFAULT_CLIENT_SECRETS)
    parser.add_argument("--token", "--token-file", dest="token", type=Path, default=DEFAULT_TOKEN_FILE)
    parser.add_argument("--auth-mode", choices=["auto", "local", "console"], default="auto")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if not args.video_id and not args.find_title:
        parser.error("Provide --video-id <ID> or --find-title <title>.")

    if str(SCRIPT_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPT_DIR))
    from upload_youtube import get_authenticated_service  # noqa: E402

    youtube = get_authenticated_service(args.client_secrets, args.token, auth_mode=args.auth_mode)
    video_id = args.video_id
    if not video_id:
        match = find_channel_video_by_title(youtube, args.find_title)
        if not match:
            raise RuntimeError(f"Could not find channel video matching title: {args.find_title!r}")
        video_id = match["video_id"]
        print(f"Matched channel video: {match['title']!r} ({video_id})", flush=True)

    result = set_thumbnail(youtube, video_id, args.thumbnail, verify=args.verify)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
