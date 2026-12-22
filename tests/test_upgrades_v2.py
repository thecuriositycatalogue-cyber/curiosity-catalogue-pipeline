"""Unit tests for the 4 pipeline upgrades:
1. Ink Explainer-style thumbnails (Cloudflare FLUX zero-text prompt + Pillow hook text)
2. Burned-in word-level ASS captions with faster-whisper + FFmpeg libass burn
3. Hands-free daily topics.json queue & mark-done
4. Two-layer YouTube channel duplicate prevention in pick_next_topic.py
"""

from __future__ import annotations

import base64
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import generate_captions  # noqa: E402
import pick_next_topic  # noqa: E402
import render_video  # noqa: E402
import thumbnail_builder  # noqa: E402


def _make_png_bytes(width: int = 1024, height: int = 1024, color: tuple[int, int, int] = (140, 210, 255)) -> bytes:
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


class InkExplainerThumbnailTests(unittest.TestCase):
    def test_ai_prompt_enforces_bright_scene_and_zero_text(self) -> None:
        prompt = thumbnail_builder.build_thumbnail_ai_prompt("sunny savannah with shocked stickman")
        self.assertIn("full-bleed 2D hand-drawn explainer comic", prompt)
        self.assertIn("no dark blue gradient", prompt)
        self.assertIn("absolutely zero text", prompt)
        self.assertIn("no words", prompt)
        self.assertIn("no letters", prompt)
        self.assertIn("no watermark", prompt)

    def test_cloudflare_flux_background_cropped_and_composited_with_yellow_text(self) -> None:
        square_png = _make_png_bytes(1024, 1024, (135, 215, 255))
        cf_payload = json.dumps({"success": True, "result": {"image": base64.b64encode(square_png).decode()}}).encode()
        seen_body: dict[str, object] = {}

        def fake_opener(req: object, timeout: float = 30.0) -> _FakeHTTPResponse:
            seen_body.update(json.loads(req.data.decode("utf-8")))  # type: ignore[attr-defined]
            return _FakeHTTPResponse(cf_payload, status=200)

        cf_env = {"CLOUDFLARE_ACCOUNT_ID": "acct_demo", "CLOUDFLARE_API_TOKEN": "tok_demo"}
        with patch.dict(os.environ, cf_env, clear=True), tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            proj_dir = Path(tmp) / "proj"
            spec = thumbnail_builder.ThumbnailSpec(
                label="A",
                headline="BRAIN = MOUTH?",
                scene_prompt="bright sunny office room with stickman panicking",
                headline_color=thumbnail_builder.YELLOW_HOOK,
                env_theme="office",
            )
            paths = thumbnail_builder.render_thumbnails_for_slug(
                "demo-ep",
                specs=[spec],
                output_dir=out_dir,
                project_dir=proj_dir,
                strict=True,
                opener=fake_opener,
                sleep_fn=lambda _: None,
            )
            self.assertEqual(len(paths), 1)
            self.assertEqual(seen_body.get("steps"), 3)
            self.assertIn("absolutely zero text", str(seen_body.get("prompt", "")))

            with Image.open(paths[0]) as im:
                self.assertEqual(im.size, (1280, 720))
                # Top-center band should contain bright yellow (#FFE600) pixels AND dark black outline pixels
                top_pixels = list(im.crop((240, 20, 1040, 190)).convert("RGB").getdata())
                has_yellow = any(r > 235 and g > 210 and b < 40 for r, g, b in top_pixels)
                has_outline_black = any(r < 30 and g < 30 and b < 30 for r, g, b in top_pixels)
                self.assertTrue(has_yellow, "Expected bright yellow #FFE600 hook text in top-center band")
                self.assertTrue(has_outline_black, "Expected thick black outline in top-center band")


class WordLevelAssCaptionsTests(unittest.TestCase):
    def test_timestamp_and_chunking_rules(self) -> None:
        self.assertEqual(generate_captions.format_ass_timestamp(0.0), "0:00:00.00")
        self.assertEqual(generate_captions.format_ass_timestamp(65.432), "0:01:05.43")

        words = [
            generate_captions.WordTiming("Why", 0.0, 0.25),
            generate_captions.WordTiming("do", 0.25, 0.40),
            generate_captions.WordTiming("you", 0.40, 0.55),
            generate_captions.WordTiming("sound", 0.55, 0.85),
            generate_captions.WordTiming("smarter?", 0.85, 1.30),
            generate_captions.WordTiming("Because", 1.90, 2.25),
            generate_captions.WordTiming("of", 2.25, 2.40),
            generate_captions.WordTiming("memory.", 2.40, 2.90),
        ]
        chunks = generate_captions.group_words_into_chunks(words, max_words=4)
        self.assertTrue(all(1 <= len(c) <= 5 for c in chunks))
        # Trailing sentence after pause starts its own chunk
        self.assertEqual([w.word for w in chunks[-1]], ["Because", "of", "memory."])

    def test_ass_document_styling_and_active_word_yellow_highlight(self) -> None:
        words = [
            generate_captions.WordTiming("brain", 0.0, 0.3),
            generate_captions.WordTiming("beats", 0.3, 0.6),
            generate_captions.WordTiming("mouth!", 0.6, 1.0),
            generate_captions.WordTiming("Wait{now}", 1.5, 1.9),
        ]
        ass = generate_captions.build_ass_document(words, max_words=4)
        self.assertIn("PlayResX: 1920", ass)
        self.assertIn("PlayResY: 1080", ass)
        self.assertIn("&H0000E6FF", ass)  # ASS BGR encoding for #FFE600
        self.assertIn("Alignment", ass)
        self.assertIn("Dialogue: 0,0:00:00.00,0:00:00.30,Default,,0,0,0,,{\\c&H0000E6FF&}BRAIN{\\c&H00FFFFFF&} BEATS MOUTH!", ass)
        self.assertIn("Dialogue: 0,0:00:00.30,0:00:00.60,Default,,0,0,0,,BRAIN {\\c&H0000E6FF&}BEATS{\\c&H00FFFFFF&} MOUTH!", ass)
        self.assertIn(r"WAIT\{NOW\}", ass)

    def test_transcribe_with_mock_whisper_model_and_ffmpeg_burn_smoke(self) -> None:
        fake_segments = [
            SimpleNamespace(
                start=0.0,
                end=1.0,
                text="Hello brain test",
                words=[
                    SimpleNamespace(word=" Hello", start=0.0, end=0.3),
                    SimpleNamespace(word=" brain", start=0.3, end=0.65),
                    SimpleNamespace(word=" test", start=0.65, end=1.0),
                ],
            )
        ]
        fake_model = MagicMock()
        fake_model.transcribe.return_value = (fake_segments, SimpleNamespace(language="en"))

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            proj_dir = tmp_path / "proj"
            seg_dir = proj_dir / "segments"
            out_dir = tmp_path / "out"
            seg_dir.mkdir(parents=True)
            out_dir.mkdir(parents=True)

            # Create tiny 1.0s audio & bright blank video segment
            master_wav = proj_dir / "master_audio.wav"
            seg_mp4 = seg_dir / "seg_01.mp4"
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "anullsrc=r=24000:cl=mono", "-t", "1.0", str(master_wav)],
                check=True,
            )
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error",
                    "-f", "lavfi", "-i", "color=c=#DCEEFF:s=1920x1080:r=30:d=1.0",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(seg_mp4),
                ],
                check=True,
            )

            ass_path = out_dir / "smoke_captions.ass"
            generate_captions.generate_ass_captions(master_wav, ass_path, whisper_model=fake_model)
            self.assertTrue(ass_path.exists())
            fake_model.transcribe.assert_called_once()
            self.assertTrue(fake_model.transcribe.call_args.kwargs["word_timestamps"])

            final_mp4 = render_video.mux_final_video(
                proj_dir,
                "smoke",
                [seg_mp4],
                out_dir,
                burn_captions=True,
                ass_path=ass_path,
                require_captions=True,
            )
            self.assertTrue(final_mp4.exists())

            # Extract frame at 0.45s (active word "BRAIN" in yellow #FFE600) and verify captions are visibly burned in
            frame_png = tmp_path / "frame.png"
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-ss", "0.45", "-i", str(final_mp4), "-frames:v", "1", str(frame_png)],
                check=True,
            )
            with Image.open(frame_png) as im:
                caption_band = list(im.crop((500, 860, 1420, 1050)).convert("RGB").getdata())
                has_yellow = any(r > 220 and g > 195 and b < 60 for r, g, b in caption_band)
                has_black = any(r < 35 and g < 35 and b < 35 for r, g, b in caption_band)
                self.assertTrue(has_yellow, "Expected yellow highlighted active word burned into bottom-center frame")
                self.assertTrue(has_black, "Expected black caption outline burned into bottom-center frame")


class TopicsQueueAndDedupTests(unittest.TestCase):
    def test_repo_topics_json_has_10_pending_and_completed_episode(self) -> None:
        topics_path = REPO_ROOT / "topics.json"
        data, topics = pick_next_topic.load_topics_queue(topics_path)
        self.assertEqual(data["channel"], "The Curiosity Catalogue")
        by_slug = {t["slug"]: t for t in topics}
        self.assertIn("why-you-sound-smarter-in-your-head", by_slug)
        self.assertEqual(by_slug["why-you-sound-smarter-in-your-head"]["status"], "done")
        pending = [t for t in topics if t["status"] == "pending"]
        self.assertEqual(len(pending), 10)
        for item in pending:
            self.assertTrue(item["slug"])
            self.assertTrue(item["title"])
            self.assertTrue(item["hook"])

    def test_similarity_catches_reworded_repeats_and_avoids_false_positives(self) -> None:
        dup1 = pick_next_topic.compute_similarity(
            "Why You Sound Smarter in Your Head",
            "Why Do You Sound So Smart Inside Your Head?",
        )
        self.assertTrue(dup1["is_duplicate"], f"Expected duplicate match: {dup1}")

        dup2 = pick_next_topic.compute_similarity(
            "Why You Forget Someone's Name 3 Seconds After Hearing It",
            "Why You Forget Names After Hearing Them",
        )
        self.assertTrue(dup2["is_duplicate"], f"Expected keyword overlap duplicate match: {dup2}")

        unique1 = pick_next_topic.compute_similarity(
            "Why Your Brain Thinks Someone Is Watching You",
            "Why Your Brain Freezes at 5 PM",
        )
        self.assertFalse(unique1["is_duplicate"], f"Unexpected false positive: {unique1}")

        unique2 = pick_next_topic.compute_similarity(
            "Why Watching Someone Yawn Makes You Yawn Too",
            "Why Certain Songs Literally Give You Goosebumps",
        )
        self.assertFalse(unique2["is_duplicate"], f"Unexpected false positive: {unique2}")

    def test_fetch_channel_videos_paginates_all_statuses(self) -> None:
        youtube = MagicMock()
        youtube.channels.return_value.list.return_value.execute.return_value = {
            "items": [
                {
                    "id": "CH_1",
                    "snippet": {"title": "The Curiosity Catalogue"},
                    "contentDetails": {"relatedPlaylists": {"uploads": "UU_UPLOADS"}},
                }
            ]
        }
        youtube.playlistItems.return_value.list.return_value.execute.side_effect = [
            {
                "items": [
                    {
                        "snippet": {"title": "Public Video One", "resourceId": {"videoId": "VID_PUB"}},
                        "contentDetails": {"videoId": "VID_PUB"},
                        "status": {"privacyStatus": "public"},
                    },
                    {
                        "snippet": {"title": "Unlisted Draft Two", "resourceId": {"videoId": "VID_UNL"}},
                        "contentDetails": {"videoId": "VID_UNL"},
                        "status": {"privacyStatus": "unlisted"},
                    },
                ],
                "nextPageToken": "PAGE_2",
            },
            {
                "items": [
                    {
                        "snippet": {"title": "Scheduled Private Three", "resourceId": {"videoId": "VID_PRV"}},
                        "contentDetails": {"videoId": "VID_PRV"},
                        "status": {"privacyStatus": "private"},
                    },
                    {
                        "snippet": {"title": "Deleted video", "resourceId": {"videoId": "VID_DEL"}},
                        "contentDetails": {"videoId": "VID_DEL"},
                        "status": {"privacyStatus": "private"},
                    },
                ],
            },
        ]
        videos = pick_next_topic.fetch_channel_videos(youtube)
        self.assertEqual([v["video_id"] for v in videos], ["VID_PUB", "VID_UNL", "VID_PRV"])
        self.assertEqual([v["privacy_status"] for v in videos], ["public", "unlisted", "private"])

    def test_select_next_unique_topic_skips_local_and_youtube_duplicates(self) -> None:
        topics = [
            {"slug": "local-done-ep", "title": "Why You Sound Smarter in Your Head", "status": "done", "video_id": "V0"},
            {"slug": "dup-local-reword", "title": "Why Do You Sound Smart Inside Your Head?", "status": "pending"},
            {"slug": "dup-youtube-match", "title": "Why You Suddenly Cringe at 5-Year-Old Memories", "status": "pending"},
            {"slug": "fresh-winner", "title": "Why Certain Songs Literally Give You Goosebumps", "status": "pending"},
        ]
        yt_videos = [
            {"source": "youtube_channel", "video_id": "YT_CRINGE", "title": "Why You Cringe at Old Memories at 2AM"},
        ]
        selected, skipped, modified = pick_next_topic.select_next_unique_topic(topics, yt_videos, now_iso="2026-12-20T10:00:00Z")
        self.assertTrue(modified)
        self.assertIsNotNone(selected)
        self.assertEqual(selected["slug"], "fresh-winner")
        self.assertEqual(len(skipped), 2)
        self.assertEqual(topics[1]["status"], "skipped_duplicate")
        self.assertEqual(topics[1]["duplicate_source"], "local_queue")
        self.assertEqual(topics[2]["status"], "skipped_duplicate")
        self.assertEqual(topics[2]["duplicate_source"], "youtube_channel")
        self.assertEqual(topics[2]["matched_video_id"], "YT_CRINGE")

    def test_pick_aborts_cleanly_on_api_failure_or_exhausted_queue(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            topics_file = tmp_path / "topics.json"
            topics_file.write_text(
                json.dumps(
                    {
                        "channel": "The Curiosity Catalogue",
                        "topics": [
                            {"slug": "only-topic", "title": "Why Music Gives You Chills", "hook": "h", "status": "pending"},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            args = SimpleNamespace(
                topics_file=topics_file,
                client_secrets=tmp_path / "cs.json",
                token=tmp_path / "tok.json",
                similarity_threshold=0.70,
                github_output=str(tmp_path / "gh_out.txt"),
            )

            # 1. API failure must return exit code 1
            with patch.object(pick_next_topic, "_build_youtube_client", side_effect=RuntimeError("API down")):
                self.assertEqual(pick_next_topic.cmd_pick(args), 1)

            # 2. All topics duplicate -> marks skipped_duplicate and returns exit code 1
            yt = MagicMock()
            with patch.object(pick_next_topic, "_build_youtube_client", return_value=yt), patch.object(
                pick_next_topic,
                "fetch_channel_videos",
                return_value=[{"source": "youtube_channel", "video_id": "YT_1", "title": "Why Music Gives You Chills"}],
            ):
                self.assertEqual(pick_next_topic.cmd_pick(args), 1)
            saved = json.loads(topics_file.read_text(encoding="utf-8"))
            self.assertEqual(saved["topics"][0]["status"], "skipped_duplicate")

    def test_mark_done_and_github_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            topics_file = tmp_path / "topics.json"
            gh_out = tmp_path / "gh_out.txt"
            topics_file.write_text(
                json.dumps(
                    {
                        "channel": "The Curiosity Catalogue",
                        "topics": [
                            {"slug": "ep-one", "title": "Episode One", "hook": "Hook 1", "thumbnail_hook": "WOW?", "status": "pending"},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            args = SimpleNamespace(
                topics_file=topics_file,
                client_secrets=tmp_path / "cs.json",
                token=tmp_path / "tok.json",
                similarity_threshold=0.70,
                github_output=str(gh_out),
            )
            with patch.object(pick_next_topic, "_build_youtube_client", return_value=MagicMock()), patch.object(
                pick_next_topic, "fetch_channel_videos", return_value=[]
            ):
                self.assertEqual(pick_next_topic.cmd_pick(args), 0)

            out_text = gh_out.read_text(encoding="utf-8")
            self.assertIn("slug=ep-one\n", out_text)
            self.assertIn("title=Episode One\n", out_text)

            pick_next_topic.mark_topic_done(topics_file, "ep-one", video_id="VID_999", completed_date="2026-12-20")
            saved = json.loads(topics_file.read_text(encoding="utf-8"))
            self.assertEqual(saved["topics"][0]["status"], "done")
            self.assertEqual(saved["topics"][0]["video_id"], "VID_999")
            self.assertEqual(saved["topics"][0]["completed_at"], "2026-12-20")


if __name__ == "__main__":
    unittest.main()
