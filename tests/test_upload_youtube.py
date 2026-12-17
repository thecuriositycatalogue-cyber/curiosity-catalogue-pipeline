"""Unit tests for playlist lookup and 409 fallback in scripts/upload_youtube.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock

from googleapiclient.errors import HttpError

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import upload_youtube  # noqa: E402


def make_http_error(status: int, reason: str, detail_reason: str | None = None) -> HttpError:
    payload: dict[str, object] = {"error": {"code": status, "message": reason}}
    if detail_reason:
        payload["error"] = {
            "code": status,
            "message": reason,
            "errors": [{"domain": "global", "reason": detail_reason, "message": reason}],
        }
    resp = SimpleNamespace(status=status, reason=reason)
    return HttpError(resp, json.dumps(payload).encode("utf-8"), uri="https://www.googleapis.com/youtube/v3/playlists")


class EnsurePlaylistAndLinkTests(unittest.TestCase):
    def test_reuses_existing_playlist_case_insensitively_across_pages(self) -> None:
        youtube = MagicMock()
        list_calls: list[dict[str, object]] = []

        def fake_list(**kwargs: object) -> MagicMock:
            list_calls.append(kwargs)
            req = MagicMock()
            if "pageToken" not in kwargs:
                req.execute.return_value = {
                    "items": [{"id": "PL_OTHER", "snippet": {"title": "Brain & Focus"}}],
                    "nextPageToken": "PAGE_2",
                }
            else:
                req.execute.return_value = {
                    "items": [{"id": "PL_HB", "snippet": {"title": "Human Behavior"}}],
                }
            return req

        youtube.playlists.return_value.list.side_effect = fake_list

        result = upload_youtube.ensure_playlist_and_link(youtube, "human behavior", "VID_123")

        self.assertEqual(
            result,
            {
                "playlist_id": "PL_HB",
                "playlist_title": "Human Behavior",
                "created": False,
                "status": "linked",
            },
        )
        self.assertEqual(
            list_calls[0],
            {"part": "snippet", "mine": True, "maxResults": 50},
        )
        self.assertEqual(
            list_calls[1],
            {"part": "snippet", "mine": True, "maxResults": 50, "pageToken": "PAGE_2"},
        )
        youtube.playlists.return_value.insert.assert_not_called()
        youtube.playlistItems.return_value.insert.assert_called_once()

    def test_creates_playlist_when_missing(self) -> None:
        youtube = MagicMock()
        youtube.playlists.return_value.list.return_value.execute.return_value = {"items": []}
        youtube.playlists.return_value.insert.return_value.execute.return_value = {
            "id": "PL_NEW",
            "snippet": {"title": "Human Behavior"},
        }

        result = upload_youtube.ensure_playlist_and_link(youtube, "Human Behavior", "VID_123")

        self.assertEqual(
            result,
            {
                "playlist_id": "PL_NEW",
                "playlist_title": "Human Behavior",
                "created": True,
                "status": "linked",
            },
        )
        youtube.playlistItems.return_value.insert.assert_called_once()

    def test_409_already_exists_falls_back_to_existing_playlist_id(self) -> None:
        youtube = MagicMock()
        list_req_empty = MagicMock()
        list_req_empty.execute.return_value = {"items": []}
        list_req_found = MagicMock()
        list_req_found.execute.return_value = {
            "items": [{"id": "PL_EXISTING", "snippet": {"title": "Human Behavior"}}]
        }
        youtube.playlists.return_value.list.side_effect = [list_req_empty, list_req_found]
        youtube.playlists.return_value.insert.return_value.execute.side_effect = make_http_error(
            409,
            "Requested entity already exists",
            detail_reason="alreadyExists",
        )

        result = upload_youtube.ensure_playlist_and_link(youtube, "human behavior", "VID_456")

        self.assertEqual(
            result,
            {
                "playlist_id": "PL_EXISTING",
                "playlist_title": "Human Behavior",
                "created": False,
                "status": "linked",
            },
        )
        self.assertEqual(youtube.playlists.return_value.list.call_count, 2)
        youtube.playlistItems.return_value.insert.assert_called_once_with(
            part="snippet",
            body={
                "snippet": {
                    "playlistId": "PL_EXISTING",
                    "resourceId": {"kind": "youtube#video", "videoId": "VID_456"},
                }
            },
        )

    def test_409_without_resolvable_playlist_does_not_crash(self) -> None:
        youtube = MagicMock()
        youtube.playlists.return_value.list.return_value.execute.return_value = {"items": []}
        youtube.playlists.return_value.insert.return_value.execute.side_effect = make_http_error(
            409,
            "Requested entity already exists",
            detail_reason="alreadyExists",
        )

        result = upload_youtube.ensure_playlist_and_link(youtube, "Human Behavior", "VID_789")

        self.assertEqual(
            result,
            {
                "playlist_id": None,
                "playlist_title": "Human Behavior",
                "created": False,
                "status": "unresolved_conflict",
            },
        )
        youtube.playlistItems.return_value.insert.assert_not_called()

    def test_non_409_http_error_still_raises(self) -> None:
        youtube = MagicMock()
        youtube.playlists.return_value.list.return_value.execute.return_value = {"items": []}
        youtube.playlists.return_value.insert.return_value.execute.side_effect = make_http_error(
            403,
            "Insufficient permissions",
            detail_reason="forbidden",
        )

        with self.assertRaises(HttpError):
            upload_youtube.ensure_playlist_and_link(youtube, "Human Behavior", "VID_999")

    def test_409_on_playlist_items_insert_does_not_crash(self) -> None:
        youtube = MagicMock()
        youtube.playlists.return_value.list.return_value.execute.return_value = {
            "items": [{"id": "PL_EXISTING", "snippet": {"title": "Human Behavior"}}]
        }
        youtube.playlistItems.return_value.insert.return_value.execute.side_effect = make_http_error(
            409,
            "Requested entity already exists",
            detail_reason="alreadyExists",
        )

        result = upload_youtube.ensure_playlist_and_link(youtube, "Human Behavior", "VID_DUP")

        self.assertEqual(
            result,
            {
                "playlist_id": "PL_EXISTING",
                "playlist_title": "Human Behavior",
                "created": False,
                "status": "already_linked",
            },
        )


if __name__ == "__main__":
    unittest.main()
