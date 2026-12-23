"""Unit tests for scripts/refresh_existing_thumbnails.py and refresh_thumbnails.yml."""

from __future__ import annotations

import base64
from io import BytesIO
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import refresh_existing_thumbnails as ret  # noqa: E402
import thumbnail_builder as tb  # noqa: E402


def _make_png_bytes(width: int = 1024, height: int = 1024, color: tuple[int, int, int] = (145, 220, 255)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="PNG")
    return buf.getvalue()


class _FakeHTTPResponse:
    def __init__(self, body: bytes, status: int = 200) -> None:
        self._body = body
        self.status = status

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> "_FakeHTTPResponse":
        return self

    def __exit__(self, *args: object) -> None:
        return None


def _build_fake_youtube() -> MagicMock:
    youtube = MagicMock()
    youtube.channels.return_value.list.return_value.execute.return_value = {
        "items": [
            {
                "id": "CH_1",
                "snippet": {"title": "The Curiosity Catalogue"},
                "contentDetails": {"relatedPlaylists": {"uploads": "UU_TEST"}},
            }
        ]
    }
    youtube.playlistItems.return_value.list.return_value.execute.side_effect = [
        {
            "items": [
                {
                    "snippet": {
                        "title": "Why You Sound Smarter in Your Head",
                        "description": "A real thought-to-speech bottleneck explains mind blanks.",
                        "resourceId": {"videoId": "VID_SMARTER"},
                        "publishedAt": "2026-12-18T17:00:00Z",
                    },
                    "contentDetails": {"videoId": "VID_SMARTER"},
                    "status": {"privacyStatus": "public"},
                }
            ],
            "nextPageToken": "PAGE_2",
        },
        {
            "items": [
                {
                    "snippet": {
                        "title": "Why Ancient Humans Feared Quiet Nights",
                        "description": "Your evolutionary survival radar still reacts to silence at 2:00 AM https://example.com #psychology",
                        "resourceId": {"videoId": "VID_NIGHTS"},
                        "publishedAt": "2026-12-10T17:00:00Z",
                    },
                    "contentDetails": {"videoId": "VID_NIGHTS"},
                    "status": {"privacyStatus": "unlisted"},
                },
                {
                    "snippet": {
                        "title": "Deleted video",
                        "resourceId": {"videoId": "VID_GONE"},
                    },
                    "contentDetails": {"videoId": "VID_GONE"},
                    "status": {"privacyStatus": "private"},
                },
            ]
        },
    ]
    youtube.thumbnails.return_value.set.return_value.execute.return_value = {"items": []}
    return youtube


class RefreshExistingThumbnailsTests(unittest.TestCase):
    def test_hook_and_prompt_extraction_matches_preset_and_derives_unmatched(self) -> None:
        catalog = ret.load_local_project_catalog(REPO_ROOT / "projects")

        spec_a, slug_a = ret.derive_thumbnail_spec_for_video(
            {"video_id": "V1", "title": "Why You Sound Smarter in Your Head", "description": ""},
            projects_catalog=catalog,
            index=0,
        )
        self.assertEqual(slug_a, "why-you-sound-smarter-in-your-head")
        self.assertEqual(spec_a.headline, "BRAIN = MOUTH?")

        spec_b, slug_b = ret.derive_thumbnail_spec_for_video(
            {
                "video_id": "V2",
                "title": "Why Ancient Humans Feared Quiet Nights",
                "description": "Evolutionary survival instincts https://example.com #brain 01:23",
            },
            projects_catalog=catalog,
            index=1,
        )
        self.assertIsNone(slug_b)
        self.assertEqual(spec_b.env_theme, "savannah")
        self.assertEqual(spec_b.headline_color, tb.WHITE_HOOK)
        self.assertLessEqual(len(spec_b.headline.split()), 4)
        self.assertGreaterEqual(len(spec_b.headline.split()), 2)
        self.assertNotIn("https", spec_b.scene_prompt.lower())
        self.assertNotIn("01:23", spec_b.scene_prompt)
        self.assertNotIn("#", spec_b.scene_prompt)

    def test_live_refresh_uploads_thumbnails_and_dry_run_skips_set(self) -> None:
        square_png = _make_png_bytes(1024, 1024, (130, 215, 255))
        cf_body = json.dumps({"success": True, "result": {"image": base64.b64encode(square_png).decode()}}).encode()
        cf_env = {"CLOUDFLARE_ACCOUNT_ID": "acct_1", "CLOUDFLARE_API_TOKEN": "tok_1"}

        with patch.dict(os.environ, cf_env, clear=True), tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "refreshed"

            # 1. Dry-run generates PNGs & report without calling thumbnails().set()
            yt_dry = _build_fake_youtube()
            report_dry = ret.refresh_channel_thumbnails(
                yt_dry,
                output_dir=out_dir,
                projects_dir=REPO_ROOT / "projects",
                dry_run=True,
                limit=1,
                provider_name="cloudflare",
                opener=lambda req, timeout=30.0: _FakeHTTPResponse(cf_body, status=200),
                sleep_fn=lambda _: None,
            )
            self.assertEqual(len(report_dry), 1)
            self.assertEqual(report_dry[0]["video_id"], "VID_SMARTER")
            self.assertEqual(report_dry[0]["status"], "dry_run_preview")
            yt_dry.thumbnails.return_value.set.assert_not_called()
            with Image.open(report_dry[0]["thumbnail_path"]) as im:
                self.assertEqual(im.size, (1280, 720))

            # 2. Live run calls thumbnails().set() for both paginated non-deleted videos
            yt_live = _build_fake_youtube()
            report_live = ret.refresh_channel_thumbnails(
                yt_live,
                output_dir=Path(tmp) / "refreshed_live",
                projects_dir=REPO_ROOT / "projects",
                dry_run=False,
                provider_name="cloudflare",
                opener=lambda req, timeout=30.0: _FakeHTTPResponse(cf_body, status=200),
                sleep_fn=lambda _: None,
            )
            self.assertEqual([r["video_id"] for r in report_live], ["VID_SMARTER", "VID_NIGHTS"])
            self.assertEqual(yt_live.thumbnails.return_value.set.call_count, 2)
            called_ids = [c.kwargs["videoId"] for c in yt_live.thumbnails.return_value.set.call_args_list]
            self.assertEqual(called_ids, ["VID_SMARTER", "VID_NIGHTS"])
            self.assertTrue(all(r["status"] == "uploaded" for r in report_live))

    def test_sensitive_terms_sanitized_contractions_clean_and_400_retries_safely(self) -> None:
        from urllib import error as urllib_error

        spec, _ = ret.derive_thumbnail_spec_for_video(
            {
                "video_id": "hWhf7qk1kI8",
                "title": "We Weren't Always Racists ( Here's What Changed It)",
                "description": "How racism and ancient hate divided early tribes.",
            },
            projects_catalog=[],
            index=0,
        )
        self.assertEqual(spec.headline, "WHAT CHANGED?")
        self.assertNotIn("racist", spec.scene_prompt.lower())
        self.assertNotIn("racism", spec.scene_prompt.lower())
        self.assertNotIn("hate", spec.scene_prompt.lower())
        self.assertNotIn("WEREN", ret.derive_hook_headline("We Weren't Ready For This"))

        # Verify HTTP 400 triggers safe generic prompt retry and succeeds end-to-end
        square_png = _make_png_bytes(1024, 1024, (130, 215, 255))
        cf_body = json.dumps({"success": True, "result": {"image": base64.b64encode(square_png).decode()}}).encode()
        cf_env = {"CLOUDFLARE_ACCOUNT_ID": "acct_1", "CLOUDFLARE_API_TOKEN": "tok_1"}
        calls = {"n": 0}

        def flaky_400_opener(req: object, timeout: float = 30.0) -> _FakeHTTPResponse:
            calls["n"] += 1
            if calls["n"] == 1:
                raise urllib_error.HTTPError(getattr(req, "full_url", ""), 400, "Bad Request", {}, None)
            return _FakeHTTPResponse(cf_body, status=200)

        yt = MagicMock()
        yt.channels.return_value.list.return_value.execute.return_value = {
            "items": [{"id": "CH_1", "snippet": {"title": "TCC"}, "contentDetails": {"relatedPlaylists": {"uploads": "UU_1"}}}]
        }
        yt.playlistItems.return_value.list.return_value.execute.return_value = {
            "items": [
                {
                    "snippet": {"title": "We Weren't Always Racists ( Here's What Changed It)", "description": "", "resourceId": {"videoId": "hWhf7qk1kI8"}},
                    "contentDetails": {"videoId": "hWhf7qk1kI8"},
                    "status": {"privacyStatus": "private"},
                }
            ]
        }
        yt.thumbnails.return_value.set.return_value.execute.return_value = {"items": []}

        with patch.dict(os.environ, cf_env, clear=True), tempfile.TemporaryDirectory() as tmp:
            report = ret.refresh_channel_thumbnails(
                yt,
                output_dir=Path(tmp) / "out",
                projects_dir=REPO_ROOT / "projects",
                dry_run=False,
                provider_name="cloudflare",
                opener=flaky_400_opener,
                sleep_fn=lambda _: None,
            )
            self.assertEqual(report[0]["status"], "uploaded")
            self.assertIn(report[0]["bg_source"], ("safe_retry", "bright_svg_fallback", "ai_cloudflare_safe_retry"))
            yt.thumbnails.return_value.set.assert_called_once()

    def test_only_local_projects_only_recent_and_403_isolation(self) -> None:
        square_png = _make_png_bytes(1024, 1024, (130, 215, 255))
        cf_body = json.dumps({"success": True, "result": {"image": base64.b64encode(square_png).decode()}}).encode()
        cf_env = {"CLOUDFLARE_ACCOUNT_ID": "acct_1", "CLOUDFLARE_API_TOKEN": "tok_1"}

        with patch.dict(os.environ, cf_env, clear=True), tempfile.TemporaryDirectory() as tmp:
            # 1. --only-local-projects skips old unrelated YouTube videos completely
            yt_local = _build_fake_youtube()
            report_local = ret.refresh_channel_thumbnails(
                yt_local,
                output_dir=Path(tmp) / "local_only",
                projects_dir=REPO_ROOT / "projects",
                only_local_projects=True,
                dry_run=True,
                provider_name="cloudflare",
                opener=lambda req, timeout=30.0: _FakeHTTPResponse(cf_body, status=200),
                sleep_fn=lambda _: None,
            )
            self.assertEqual([r["video_id"] for r in report_local], ["VID_SMARTER"])

            # 2. --only-recent 1 picks newest by published_at
            yt_recent = _build_fake_youtube()
            report_recent = ret.refresh_channel_thumbnails(
                yt_recent,
                output_dir=Path(tmp) / "recent_only",
                projects_dir=REPO_ROOT / "projects",
                only_recent=1,
                dry_run=True,
                provider_name="cloudflare",
                opener=lambda req, timeout=30.0: _FakeHTTPResponse(cf_body, status=200),
                sleep_fn=lambda _: None,
            )
            self.assertEqual([r["video_id"] for r in report_recent], ["VID_SMARTER"])

            # 3. 403 on first video logs upload_failed and still finishes second video
            yt_403 = _build_fake_youtube()
            yt_403.thumbnails.return_value.set.return_value.execute.side_effect = [
                RuntimeError("HttpError 403 forbidden"),
                {"items": []},
            ]
            report_403 = ret.refresh_channel_thumbnails(
                yt_403,
                output_dir=Path(tmp) / "mixed_403",
                projects_dir=REPO_ROOT / "projects",
                dry_run=False,
                provider_name="cloudflare",
                opener=lambda req, timeout=30.0: _FakeHTTPResponse(cf_body, status=200),
                sleep_fn=lambda _: None,
            )
            self.assertEqual([r["status"] for r in report_403], ["upload_failed", "uploaded"])

    def test_workflow_file_contains_required_inputs_and_secrets(self) -> None:
        wf_path = REPO_ROOT / ".github" / "workflows" / "refresh_thumbnails.yml"
        self.assertTrue(wf_path.exists())
        wf_text = wf_path.read_text(encoding="utf-8")
        self.assertIn("workflow_dispatch:", wf_text)
        self.assertIn("dry_run:", wf_text)
        self.assertIn("only_recent:", wf_text)
        self.assertIn("only_local_projects:", wf_text)
        self.assertIn("CLOUDFLARE_ACCOUNT_ID", wf_text)
        self.assertIn("CLOUDFLARE_API_TOKEN", wf_text)
        self.assertIn("refresh_existing_thumbnails.py", wf_text)
        self.assertIn("upload-artifact@v4", wf_text)


if __name__ == "__main__":
    unittest.main()
