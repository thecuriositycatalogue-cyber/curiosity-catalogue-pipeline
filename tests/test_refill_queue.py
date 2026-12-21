"""Unit tests for scripts/refill_queue.py and Gemini auto-refill workflow wiring."""

from __future__ import annotations

import json
from pathlib import Path
import re
import sys
import tempfile
import unittest
from unittest.mock import MagicMock
from urllib import error as urllib_error

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import generate_frames as gf  # noqa: E402
import refill_queue as rq  # noqa: E402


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


def _wrap_gemini_response(payload: dict[str, object]) -> bytes:
    return json.dumps(
        {
            "candidates": [
                {
                    "content": {
                        "parts": [{"text": json.dumps(payload)}],
                    }
                }
            ]
        }
    ).encode("utf-8")


def _make_fake_episode_payload(title: str) -> dict[str, object]:
    sentences = []
    for i in range(1, 61):
        act = min(5, 1 + (i - 1) // 12)
        text = (
            f"In everyday life across America, moment {i} reveals how your brain quietly turns "
            "a simple social puzzle into a lasting evolutionary reflex you notice right away."
            if i == 1
            else f"Here is sentence number {i} explaining how human memory and attention shape {title.lower()} during ordinary days."
        )
        beats = [
            {
                "action": "thinking_scratch",
                "prop_type": "clock",
                "label": f"IDEA {i}",
                "scene_prompt": (
                    "Expressive round-head stickman inside a simple flat-colored pastel studio room "
                    "against a crisp white background with a floating speech bubble and thought bubble"
                ),
            },
            {
                "action": "pointing_chart",
                "prop_type": "brain",
                "label": f"STEP {i}",
                "scene_prompt": (
                    "Simple flat-colored sunny street with expressive round-head stickman walking calmly "
                    "beside a flat dark blue background corner and minimal props"
                ),
            },
        ]
        if i == 1:
            beats.append(
                {
                    "action": "shocked_recoil",
                    "prop_type": "lamp",
                    "label": "WAIT WHAT",
                    "scene_prompt": "Simple warm pastel bedroom with expressive round-head stickman sitting up wide-eyed near a lamp",
                }
            )
        sentences.append({"act": act, "sfx": "thud" if i == 1 else None, "text": text, "beats": beats})

    return {
        "sentences": sentences,
        "metadata": {
            "description_hook": f"{title} comes down to a surprising evolutionary brain habit.\nDiscover the real science behind everyday social quirks.",
            "chapters": [
                {"timestamp": "00:00", "title": "The Hook", "match": "moment 1 reveals"},
                {"timestamp": "02:00", "title": "The Science", "match": "sentence number 13"},
                {"timestamp": "04:00", "title": "The Circuit", "match": "sentence number 25"},
                {"timestamp": "06:30", "title": "The Fixes", "match": "sentence number 37"},
                {"timestamp": "09:00", "title": "Takeaway", "match": "sentence number 49"},
            ],
            "description_body": "A practical psychology breakdown.",
            "tags": ["human psychology", "brain science", "evolutionary psychology", "everyday habits", "The Curiosity Catalogue"],
            "target_queries": ["brain habit", "evolutionary psychology", "social quirks"],
            "playlist": "Human Behavior",
            "comment_hook": "Have you noticed this happening in your week?",
            "ab_variants": [
                {"variant": "A", "title": title, "headline": "FAKE LAZY?"},
                {"variant": "B", "title": f"{title} Explained", "headline": "BRAIN GLITCH?"},
                {"variant": "C", "title": f"Why {title}", "headline": "WAIT WHAT?"},
            ],
        },
    }


def _make_fake_youtube(titles: list[str]) -> MagicMock:
    yt = MagicMock()
    yt.channels.return_value.list.return_value.execute.return_value = {
        "items": [{"id": "CH_1", "snippet": {"title": "The Curiosity Catalogue"}, "contentDetails": {"relatedPlaylists": {"uploads": "UU_1"}}}]
    }
    yt.playlistItems.return_value.list.return_value.execute.return_value = {
        "items": [
            {
                "snippet": {"title": t, "resourceId": {"videoId": f"VID_{idx}"}},
                "contentDetails": {"videoId": f"VID_{idx}"},
                "status": {"privacyStatus": "public"},
            }
            for idx, t in enumerate(titles, start=1)
        ]
    }
    return yt


class RefillQueueTests(unittest.TestCase):
    def test_skips_api_calls_when_queue_has_enough_pending_topics(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            topics_file = tmp_path / "topics.json"
            topics_file.write_text(
                json.dumps(
                    {
                        "channel": "The Curiosity Catalogue",
                        "topics": [
                            {"slug": "a", "title": "Topic A", "status": "pending"},
                            {"slug": "b", "title": "Topic B", "status": "pending"},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            called = {"http": 0}

            def fail_opener(req: object, timeout: float = 120.0) -> _FakeHTTPResponse:
                called["http"] += 1
                raise AssertionError("Gemini API should not be called when queue is healthy")

            res = rq.refill_queue(
                topics_file=topics_file,
                projects_dir=tmp_path / "projects",
                min_pending=2,
                count=5,
                api_key="fake_key",
                opener=fail_opener,
                youtube_client=MagicMock(),
            )
            self.assertEqual(res["status"], "skipped_sufficient")
            self.assertEqual(called["http"], 0)

    def test_fallback_model_on_429_and_duplicate_filtering_and_schema_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            topics_file = tmp_path / "topics.json"
            projects_dir = tmp_path / "projects"
            projects_dir.mkdir()
            topics_file.write_text(
                json.dumps(
                    {
                        "channel": "The Curiosity Catalogue",
                        "topics": [
                            {"slug": "why-you-sound-smarter-in-your-head", "title": "Why You Sound Smarter in Your Head", "status": "done"},
                            {"slug": "last-pending", "title": "Why Yawning Is Contagious", "status": "pending"},
                        ],
                    }
                ),
                encoding="utf-8",
            )

            ideas_payload = {
                "ideas": [
                    # Duplicate of live YouTube video (should be rejected!)
                    {
                        "slug": "reworded-cringe",
                        "title": "Why You Suddenly Cringe at Old Memories at Night",
                        "hook": "dup hook",
                        "thumbnail_hook": "WHY CRINGE?",
                        "playlist": "Brain & Focus",
                    },
                    # Duplicate of local done topic (should be rejected!)
                    {
                        "slug": "smarter-head-dup",
                        "title": "Why Do You Sound Smart Inside Your Head?",
                        "hook": "dup hook 2",
                        "thumbnail_hook": "BRAIN?",
                        "playlist": "Brain & Focus",
                    },
                    # Brand-new winner (should be accepted!)
                    {
                        "slug": "why-songs-get-stuck-in-your-head",
                        "title": "Why Catchy Songs Get Stuck on Loop in Your Brain",
                        "hook": "Why does one chorus replay inside your head for three days straight?",
                        "thumbnail_hook": "BRAIN LOOP?",
                        "playlist": "Brain & Focus",
                    },
                ]
            }
            ep_payload = _make_fake_episode_payload("Why Catchy Songs Get Stuck on Loop in Your Brain")
            seen_urls: list[str] = []

            def fake_opener(req: object, timeout: float = 120.0) -> _FakeHTTPResponse:
                url = getattr(req, "full_url", "")
                seen_urls.append(url)
                self.assertEqual(req.get_header("X-goog-api-key"), "test_gemini_key")  # type: ignore[attr-defined]
                # First call (gemini-3.8-flash on ideas) hits 429 -> must fall back to gemini-3.5-flash-lite
                if len(seen_urls) == 1:
                    self.assertIn("gemini-3.8-flash", url)
                    raise urllib_error.HTTPError(url, 429, "Too Many Requests", {}, None)
                if len(seen_urls) == 2:
                    self.assertIn("gemini-3.5-flash-lite", url)
                    return _FakeHTTPResponse(_wrap_gemini_response(ideas_payload), status=200)
                return _FakeHTTPResponse(_wrap_gemini_response(ep_payload), status=200)

            yt = _make_fake_youtube(["Why You Cringe at Old Memories"])
            res = rq.refill_queue(
                topics_file=topics_file,
                projects_dir=projects_dir,
                min_pending=2,
                count=1,
                api_key="test_gemini_key",
                opener=fake_opener,
                youtube_client=yt,
            )
            self.assertEqual(res["status"], "refilled")
            self.assertEqual(len(res["rejected"]), 2)
            self.assertEqual(len(res["added"]), 1)
            self.assertEqual(res["added"][0]["slug"], "why-songs-get-stuck-in-your-head")

            # Verify written episode files pass sanitization & loader checks
            ep_dir = projects_dir / "why-songs-get-stuck-in-your-head"
            script_data = json.loads((ep_dir / "script.json").read_text(encoding="utf-8"))
            prompts_data = json.loads((ep_dir / "scenes_prompts.json").read_text(encoding="utf-8"))

            self.assertEqual(script_data["sentence_count"], 60)
            self.assertEqual(script_data["visual_beat_count"], 121)
            # Locked single narrator voice & zero America/US mentions
            self.assertTrue(all(s["speaker"] == "narrator" for s in script_data["sentences"]))
            region_pat = re.compile(r"\b(America|Americans|American|United States|USA|U\.S\.|US)\b")
            self.assertTrue(all(region_pat.search(s["text"]) is None for s in script_data["sentences"]))
            # Zero consecutive duplicate layouts
            layouts = [b["layout"] for b in script_data["beats"]]
            self.assertTrue(all(layouts[i] != layouts[i - 1] for i in range(1, len(layouts))))

            # Cleaned full-bleed colored scenes with no white voids / dark blue / bubbles
            self.assertEqual(prompts_data["style_lock"], gf.VISUAL_BIBLE_BASE)
            self.assertTrue(all(sc["bg"] == "light" for sc in prompts_data["scenes"]))
            for sc in prompts_data["scenes"]:
                low = sc["prompt"].lower()
                self.assertNotIn("speech bubble", low)
                self.assertNotIn("thought bubble", low)
                self.assertNotIn("white background", low)
                self.assertNotIn("dark blue", low)

            # topics.json updated with new pending entry
            saved_topics = json.loads(topics_file.read_text(encoding="utf-8"))["topics"]
            self.assertEqual(saved_topics[-1]["slug"], "why-songs-get-stuck-in-your-head")
            self.assertEqual(saved_topics[-1]["status"], "pending")

    def test_cloud_render_workflow_wires_refill_queue_and_gemini_secret(self) -> None:
        wf_text = (REPO_ROOT / ".github" / "workflows" / "cloud_render.yml").read_text(encoding="utf-8")
        self.assertIn("scripts/refill_queue.py", wf_text)
        self.assertIn("GEMINI_API_KEY: ${{ secrets.GEMINI_API_KEY }}", wf_text)
        self.assertIn("git add topics.json projects/", wf_text)
        self.assertLess(wf_text.index("refill_queue.py"), wf_text.index("pick_next_topic.py pick"))


if __name__ == "__main__":
    unittest.main()
