"""Unit tests for playlist lookup and 409 fallback in scripts/upload_youtube.py."""

from __future__ import annotations

from contextlib import redirect_stdout
from datetime import datetime, timedelta, timezone
from io import StringIO
import json
import random
import re
import sys
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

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


class ScheduleRandomizationTests(unittest.TestCase):
    def test_auto_schedule_randomizes_within_17_to_21_utc_bounds(self) -> None:
        now_utc = datetime(2026, 12, 22, 10, 15, 0, tzinfo=timezone.utc)
        rng = random.Random(12345)
        seen_timestamps: set[str] = set()

        for _ in range(200):
            info = upload_youtube.resolve_schedule_time("auto", now_utc=now_utc, rng=rng)
            utc_str = info["publish_at_utc"]
            self.assertRegex(utc_str, r"^2026-12-22T(1[7-9]|20|21):\d{2}:00Z$")
            parsed = datetime.fromisoformat(utc_str.replace("Z", "+00:00"))
            self.assertGreaterEqual(parsed, datetime(2026, 12, 22, 17, 0, 0, tzinfo=timezone.utc))
            self.assertLessEqual(parsed, datetime(2026, 12, 22, 21, 0, 0, tzinfo=timezone.utc))
            self.assertTrue(info["in_us_peak_window"])
            self.assertIn("IST", info["publish_at_ist"])
            seen_timestamps.add(utc_str)

        self.assertGreater(len(seen_timestamps), 50)

    def test_past_17_utc_schedules_next_day_window(self) -> None:
        for hour, minute in [(17, 0), (18, 30), (22, 15)]:
            now_utc = datetime(2026, 12, 22, hour, minute, 0, tzinfo=timezone.utc)
            info = upload_youtube.resolve_schedule_time("auto", now_utc=now_utc, rng=random.Random(7))
            parsed = datetime.fromisoformat(info["publish_at_utc"].replace("Z", "+00:00"))
            self.assertEqual(parsed.date(), datetime(2026, 12, 23).date())
            self.assertGreaterEqual(parsed, datetime(2026, 12, 23, 17, 0, 0, tzinfo=timezone.utc))
            self.assertLessEqual(parsed, datetime(2026, 12, 23, 21, 0, 0, tzinfo=timezone.utc))

    def test_within_30_minutes_of_chosen_time_advances_to_next_day(self) -> None:
        now_utc = datetime(2026, 12, 22, 16, 45, 0, tzinfo=timezone.utc)
        # Offset 10 min -> 17:10:00Z is only 25 min away -> must shift to 2026-12-23T17:10:00Z
        with patch.object(upload_youtube.random, "randint", return_value=10):
            info_next = upload_youtube.resolve_schedule_time("auto", now_utc=now_utc)
        self.assertEqual(info_next["publish_at_utc"], "2026-12-23T17:10:00Z")

        # Offset 120 min -> 19:00:00Z is 2h15m away -> stays on 2026-12-22T19:00:00Z
        with patch.object(upload_youtube.random, "randint", return_value=120):
            info_today = upload_youtube.resolve_schedule_time("auto", now_utc=now_utc)
        self.assertEqual(info_today["publish_at_utc"], "2026-12-22T19:00:00Z")

    def test_dry_run_scheduled_upload_forces_private_and_logs_utc_and_ist(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_dir = root / "output"
            proj_dir = root / "projects" / "demo-slug"
            out_dir.mkdir(parents=True)
            proj_dir.mkdir(parents=True)
            (out_dir / "demo-slug_final.mp4").write_bytes(b"mp4")
            (out_dir / "demo-slug_package.md").write_text(
                "# Title\nTest Video\n\n## Description\nHello world\n\n## Privacy\npublic\n",
                encoding="utf-8",
            )

            args = upload_youtube.build_parser().parse_args([
                "--slug", "demo-slug",
                "--output-dir", str(out_dir),
                "--schedule", "auto",
                "--dry-run",
            ])

            buf = StringIO()
            orig_resolve = upload_youtube.resolve_schedule_time
            with patch.object(upload_youtube, "BASE_DIR", root), patch.object(
                upload_youtube,
                "resolve_schedule_time",
                side_effect=lambda s: orig_resolve(
                    s,
                    now_utc=datetime(2026, 12, 22, 10, 15, 0, tzinfo=timezone.utc),
                    rng=random.Random(99),
                ),
            ), redirect_stdout(buf):
                summary = upload_youtube.upload_bundle(args)

            stdout = buf.getvalue()
            status = summary["metadata"]["status"]
            self.assertEqual(status["privacyStatus"], "private")
            self.assertRegex(status["publishAt"], r"^2026-12-22T(1[7-9]|20|21):\d{2}:00Z$")
            self.assertIn(status["publishAt"], stdout)
            self.assertIn("IST", stdout)


if __name__ == "__main__":
    unittest.main()
