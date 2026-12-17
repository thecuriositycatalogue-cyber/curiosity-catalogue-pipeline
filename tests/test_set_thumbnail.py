"""Unit tests for scripts/set_thumbnail.py and its integration in upload_youtube.py."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
import unittest
from unittest.mock import MagicMock

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import set_thumbnail  # noqa: E402
import upload_youtube  # noqa: E402


class SetThumbnailTests(unittest.TestCase):
    def test_upload_youtube_reuses_set_thumbnail_helper(self) -> None:
        self.assertIs(upload_youtube.set_thumbnail, set_thumbnail.set_thumbnail)

    def test_set_thumbnail_uploads_and_verifies(self) -> None:
        youtube = MagicMock()
        youtube.thumbnails.return_value.set.return_value.execute.return_value = {
            "items": [{"maxres": {"url": "https://i.ytimg.com/vi/VID_1/maxresdefault.jpg"}}]
        }
        youtube.videos.return_value.list.return_value.execute.return_value = {
            "items": [
                {
                    "snippet": {
                        "title": "Test Video",
                        "thumbnails": {"maxres": {"url": "https://i.ytimg.com/vi/VID_1/maxresdefault.jpg"}},
                    },
                    "status": {"privacyStatus": "private", "publishAt": "2026-12-18T17:00:00Z"},
                }
            ]
        }

        with tempfile.TemporaryDirectory() as tmp:
            thumb = Path(tmp) / "thumb.png"
            thumb.write_bytes(b"\x89PNG\r\n\x1a\nfake")
            result = set_thumbnail.set_thumbnail(youtube, "VID_1", thumb, verify=True)

        self.assertEqual(result["status"], "uploaded")
        self.assertEqual(result["video_id"], "VID_1")
        self.assertEqual(result["verification"]["publishAt"], "2026-12-18T17:00:00Z")
        youtube.thumbnails.return_value.set.assert_called_once()

    def test_find_channel_video_by_title_matches_case_insensitively(self) -> None:
        youtube = MagicMock()
        youtube.channels.return_value.list.return_value.execute.return_value = {
            "items": [{"contentDetails": {"relatedPlaylists": {"uploads": "UU_123"}}}]
        }
        youtube.playlistItems.return_value.list.return_value.execute.return_value = {
            "items": [
                {
                    "snippet": {"title": "Other Video", "resourceId": {"videoId": "VID_A"}},
                    "status": {"privacyStatus": "public"},
                },
                {
                    "snippet": {"title": "Why 1 Tiny Moment Makes You Cry", "resourceId": {"videoId": "lM4kv2VYBh0"}},
                    "status": {"privacyStatus": "private"},
                },
            ]
        }

        match = set_thumbnail.find_channel_video_by_title(youtube, "why 1 tiny moment makes you cry")
        self.assertIsNotNone(match)
        assert match is not None
        self.assertEqual(match["video_id"], "lM4kv2VYBh0")

    def test_missing_thumbnail_raises_file_not_found(self) -> None:
        youtube = MagicMock()
        with self.assertRaises(FileNotFoundError):
            set_thumbnail.set_thumbnail(youtube, "VID_1", Path("/nonexistent/thumb.png"))


if __name__ == "__main__":
    unittest.main()
