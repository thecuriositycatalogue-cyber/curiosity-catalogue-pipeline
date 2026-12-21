"""Unit tests for scripts/post_pending_comments.py."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest
from unittest.mock import MagicMock

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import post_pending_comments as ppc  # noqa: E402


def _make_fake_youtube(*, existing_comments: dict[str, list[dict[str, object]]]) -> MagicMock:
    yt = MagicMock()
    yt.channels.return_value.list.return_value.execute.return_value = {
        "items": [
            {
                "id": "CH_OWNER",
                "snippet": {"title": "The Curiosity Catalogue"},
                "contentDetails": {"relatedPlaylists": {"uploads": "UU_1"}},
            }
        ]
    }
    yt.playlistItems.return_value.list.return_value.execute.return_value = {
        "items": [
            {
                "snippet": {"title": "Why 1 Silent Pause Commands Any Room", "resourceId": {"videoId": "VID_PUB_NEW"}},
                "contentDetails": {"videoId": "VID_PUB_NEW"},
                "status": {"privacyStatus": "public"},
            },
            {
                "snippet": {"title": "The 5 PM Brain Freeze Explained", "resourceId": {"videoId": "VID_PUB_DONE"}},
                "contentDetails": {"videoId": "VID_PUB_DONE"},
                "status": {"privacyStatus": "public"},
            },
            {
                "snippet": {"title": "Why You Sound Smarter in Your Head", "resourceId": {"videoId": "VID_PRIV"}},
                "contentDetails": {"videoId": "VID_PRIV"},
                "status": {"privacyStatus": "private"},
            },
            {
                "snippet": {"title": "Old Unrelated Video Not In Projects", "resourceId": {"videoId": "VID_OLD"}},
                "contentDetails": {"videoId": "VID_OLD"},
                "status": {"privacyStatus": "public"},
            },
        ]
    }

    def list_comments(**kwargs: object) -> MagicMock:
        m = MagicMock()
        vid = str(kwargs.get("videoId") or "")
        m.execute.return_value = {"items": existing_comments.get(vid, [])}
        return m

    yt.commentThreads.return_value.list.side_effect = list_comments
    yt.commentThreads.return_value.insert.return_value.execute.return_value = {"id": "CMT_NEW"}
    return yt


class PostPendingCommentsTests(unittest.TestCase):
    def test_posts_only_on_public_local_project_videos_without_owner_comment(self) -> None:
        yt = _make_fake_youtube(
            existing_comments={
                "VID_PUB_NEW": [],
                "VID_PUB_DONE": [
                    {
                        "snippet": {
                            "topLevelComment": {
                                "snippet": {
                                    "authorChannelId": {"value": "CH_OWNER"},
                                    "textDisplay": "Existing owner comment",
                                }
                            }
                        }
                    }
                ],
            }
        )
        res = ppc.post_pending_comments(
            yt,
            projects_dir=REPO_ROOT / "projects",
            topics_file=REPO_ROOT / "topics.json",
        )
        by_id = {r["video_id"]: r for r in res}
        self.assertEqual(by_id["VID_PUB_NEW"]["status"], "posted")
        self.assertEqual(by_id["VID_PUB_DONE"]["status"], "already_commented")
        self.assertNotIn("VID_PRIV", by_id)
        self.assertNotIn("VID_OLD", by_id)
        yt.commentThreads.return_value.insert.assert_called_once()

    def test_dry_run_skips_insert(self) -> None:
        yt = _make_fake_youtube(existing_comments={"VID_PUB_NEW": []})
        res = ppc.post_pending_comments(
            yt,
            projects_dir=REPO_ROOT / "projects",
            topics_file=REPO_ROOT / "topics.json",
            video_ids=["VID_PUB_NEW"],
            dry_run=True,
        )
        self.assertEqual(res[0]["status"], "dry_run_would_post")
        yt.commentThreads.return_value.insert.assert_not_called()

    def test_cloud_render_workflow_calls_post_pending_comments(self) -> None:
        wf_text = (REPO_ROOT / ".github" / "workflows" / "cloud_render.yml").read_text(encoding="utf-8")
        self.assertIn("scripts/post_pending_comments.py", wf_text)


if __name__ == "__main__":
    unittest.main()
