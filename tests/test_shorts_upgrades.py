"""Tests for the Shorts upgrades ported from the long-form workflow.

Covers: beat normalization (prompt/action/prop), script humanity polish,
duration trimming, growth-signal loading + teaser ranking, worker-TTS
delegation with expression tags, word-aligned caption remapping, SRT
sidecar writing, FLUX-background cover support, Short QA parity checks
(humanity/acting/captions), and attempt quarantine for both queues.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "kaggle_worker"))

import shorts_factory as sf  # noqa: E402


class BeatNormalizeTests(unittest.TestCase):
    def test_defaults_and_expression_sanitization(self) -> None:
        beats = sf._normalize_short_beats([
            {"text": "Your brain replays cringe at 2am.", "expression": "bogus"},
            {"text": "  ", "expression": "shocked"},
            {"text": "Then it finally lets go.", "expression": "CURIOUS", "action": "slumping", "prop": "phone"},
        ])
        self.assertEqual(len(beats), 2)
        self.assertEqual(beats[0]["expression"], "curious")
        self.assertEqual(beats[1]["expression"], "curious")
        self.assertIn("Character action: slumping", beats[1]["prompt"])
        self.assertIn("Key prop: phone", beats[1]["prompt"])
        self.assertTrue(all(b["overlay"] and b["prop"] for b in beats))

    def test_trim_reduces_estimated_duration(self) -> None:
        beats = [
            {"text": ("word " * 18) + ". Short punch here. And one more clause follows now."},
            {"text": ("word " * 18) + ". Another short line. Plus a final clause here too."},
            {"text": ("word " * 18) + ". Third beat sentence here. And its closing clause."},
            {"text": ("word " * 18) + ". Fourth beat sentence here. And its closing clause."},
            {"text": ("word " * 18) + ". Fifth beat sentence here. And its closing clause."},
            {"text": ("word " * 18) + ". Sixth beat sentence here. And its closing clause."},
        ]
        before = sf._estimate_beats_duration(beats)
        trimmed = sf._trim_beats_to_duration(beats, max_sec=40.0)
        self.assertGreater(before, 40.0)
        self.assertLessEqual(sf._estimate_beats_duration(trimmed), 40.0)
        self.assertGreaterEqual(len(trimmed), 4)


class PolishTests(unittest.TestCase):
    def test_no_api_key_returns_original_beats(self) -> None:
        beats = [{"text": "Have you ever wondered why your brain does this?"}] * 6
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": ""}):
            self.assertEqual(sf._polish_short_beats(list(beats), title="T", concept="C"), beats)

    def test_rewrite_used_only_when_lint_improves(self) -> None:
        bad = [{"text": "Have you ever wondered about this fascinating journey?"} for _ in range(6)]
        good = [
            {"text": "2:14 AM. Phone glowing. Brain replaying that cringe again."},
            {"text": "It is not you being dramatic at all tonight."},
            {"text": "But why does it only replay the most embarrassing version?"},
            {"text": "Your brain stores social threat like an alarm bell that never sleeps."},
            {"text": "Name it out loud and the replay loses its grip in seconds."},
            {"text": "2:14 AM replay again? Name it and break the loop."},
        ]
        payload = {"beats": good}
        lint_before = sf._lint_short_beats(bad)
        self.assertLess(int(lint_before.get("score") or 100), 60)
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}), mock.patch.object(
            sf, "_call_gemini_json", return_value=payload
        ):
            out = sf._polish_short_beats(list(bad), title="T", concept="C")
        self.assertEqual([b["text"] for b in out], [b["text"] for b in good])
        self.assertTrue(all(b.get("prompt") for b in out))


class GrowthSignalsTests(unittest.TestCase):
    def test_loader_and_views_index(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ideas = Path(td)
            (ideas / "latest_outliers.json").write_text(
                json.dumps({"outliers": [{"title": "Outlier Brain Angle"}]}), encoding="utf-8"
            )
            (ideas / "latest_analytics.json").write_text(
                json.dumps({"videos": [{"video_id": "abc123", "title": "Winner Vid", "views": 9000}]}),
                encoding="utf-8",
            )
            text = sf.load_short_growth_signals_text(ideas_dir=ideas)
            self.assertIn("Outlier Brain Angle", text)
            self.assertIn("Winner Vid", text)
            index = sf._analytics_views_index(ideas_dir=ideas)
            self.assertEqual(index["abc123"], 9000)
            self.assertEqual(index["winner vid"], 9000)

    def test_teaser_ranking_prefers_viewed_episode(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            topics = Path(td) / "topics.json"
            topics.write_text(json.dumps({"topics": [
                {"slug": "ep-low", "title": "Low Vid", "video_id": "low1", "status": "done"},
                {"slug": "ep-high", "title": "High Vid", "video_id": "high1", "status": "done"},
                {"slug": "ep-mid", "title": "Mid Vid", "video_id": "mid1", "status": "done"},
            ]}), encoding="utf-8")
            views = {"low1": 10, "high1": 5000, "mid1": 100}
            with mock.patch.object(sf, "_analytics_views_index", return_value=views):
                picked_ids = {sf._pick_long_video_for_teaser(topics)["video_id"] for _ in range(6)}
            # Rotation stays within the proven top-3, never an unseen fallback.
            self.assertTrue(picked_ids)
            self.assertNotIn("62bPxQ0NMQU", picked_ids)


class QueueAttemptTests(unittest.TestCase):
    def _write_queue(self, path: Path, shorts: list[dict]) -> None:
        path.write_text(json.dumps({"shorts": shorts}), encoding="utf-8")

    def test_pick_quarantines_capped_item_and_skips_it(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            q = Path(td) / "q.json"
            self._write_queue(q, [
                {"slug": "short-bad", "title": "Bad #Shorts", "status": "pending", "attempts": 3},
                {"slug": "short-good", "title": "Good #Shorts", "status": "pending", "attempts": 1},
            ])
            item, all_shorts, _data = sf._pick_next_standalone(q)
            self.assertEqual(item["slug"], "short-good")
            self.assertEqual(all_shorts[0]["status"], "failed")

    def test_pick_raises_when_none_pending(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            q = Path(td) / "q.json"
            self._write_queue(q, [{"slug": "short-x", "title": "X #Shorts", "status": "done"}])
            with self.assertRaises(RuntimeError):
                sf._pick_next_standalone(q)

    def test_record_attempt_quarantines_at_cap(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            q = Path(td) / "q.json"
            item = {"slug": "short-flaky", "title": "Flaky #Shorts", "status": "pending", "attempts": 2}
            data = {"shorts": [item]}
            sf._record_short_attempt(q, data, [item], item, "TTS boom")
            saved = json.loads(q.read_text(encoding="utf-8"))["shorts"][0]
            self.assertEqual(saved["attempts"], 3)
            self.assertEqual(saved["status"], "failed")
            self.assertIn("TTS boom", saved["last_error"])


class TtsDelegationTests(unittest.TestCase):
    def test_delegates_to_worker_with_expression_tags(self) -> None:
        captured: dict = {}
        fake_worker = types.ModuleType("worker")

        def fake_synth(scenes, out_wav, *, input_dir, timings_out, dry_run=False, _force_chatterbox=False):  # noqa: ANN001
            captured["scenes"] = scenes
            timings = [
                {"scene_id": s["scene_id"], "text": s["narration_text"], "start_sec": 0, "end_sec": 1, "duration_sec": 1}
                for s in scenes
            ]
            Path(timings_out).write_text(json.dumps(timings), encoding="utf-8")
            Path(out_wav).write_bytes(b"RIFFfake")
            return Path(out_wav)

        fake_worker.synthesize_audio_chatterbox_cpu = fake_synth  # type: ignore[attr-defined]
        beats = [
            {"text": "Hello curious minds.", "expression": "shocked"},
            {"text": "Second line here.", "expression": "curious"},
        ]
        with tempfile.TemporaryDirectory() as td, mock.patch.dict(sys.modules, {"worker": fake_worker}):
            timings = sf._synthesize_short_audio_cpu(beats, Path(td) / "a.wav")
        self.assertEqual(captured["scenes"][0]["narration_text"], "<gasp> Hello curious minds.")
        self.assertEqual(captured["scenes"][1]["narration_text"], "<chuckle> Second line here.")
        self.assertEqual(len(timings), 2)


class CaptionTests(unittest.TestCase):
    def test_word_align_remaps_plan_captions(self) -> None:
        import generate_captions as gc

        class W:
            def __init__(self, word: str, start: float, end: float) -> None:
                self.word, self.start, self.end = word, start, end

        words = [W("hello", 0.0, 0.3), W("brave", 0.3, 0.6), W("new", 0.6, 0.9), W("world", 0.9, 1.2), W("again", 2.0, 2.3), W("now", 2.3, 2.6)]
        plan = [
            {"start": 0.0, "end": 1.5, "captions": [{"text": "OLD", "start": 0, "end": 1.5}]},
            {"start": 1.5, "end": 3.0, "captions": [{"text": "OLD2", "start": 1.5, "end": 3.0}]},
        ]
        with mock.patch.object(gc, "transcribe_word_timestamps", return_value=words):
            applied = sf._word_align_plan_captions(plan, Path("ignored.wav"))
        self.assertGreater(applied, 0)
        self.assertEqual(plan[0]["captions"][0]["text"], "hello brave new")
        self.assertEqual(plan[1]["captions"][-1]["text"], "again now")

    def test_srt_writer_format(self) -> None:
        plan = [{"start": 0, "end": 2, "captions": [{"text": "HELLO WORLD", "start": 0, "end": 1}, {"text": "AGAIN", "start": 1, "end": 2}]}]
        with tempfile.TemporaryDirectory() as td:
            out = sf._write_plan_srt(plan, Path(td) / "c.srt")
            text = out.read_text(encoding="utf-8")
        self.assertIn("1\n00:00:00,000 --> 00:00:01,000\nHELLO WORLD", text)
        self.assertIn("2\n00:00:01,000 --> 00:00:02,000\nAGAIN", text)


class CoverBgTests(unittest.TestCase):
    def test_render_short_cover_with_flux_bg_path(self) -> None:
        import cpu_thumbnails as ct
        from PIL import Image

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            bg = td_path / "bg.png"
            Image.new("RGB", (1280, 720), (40, 90, 160)).save(bg)
            cfg = ct.CpuThumbConfig(slug="test-short", hook="BRAIN GLITCH?", bg_path=bg)
            out = ct.render_short_cover(cfg, td_path / "cover.png")
            with Image.open(out) as img:
                self.assertEqual(img.size, (1080, 1920))


class ShortQaParityTests(unittest.TestCase):
    def test_humanity_and_acting_checks_present(self) -> None:
        import action_director as ad
        import qa_gate as qg

        scenes = [{"scene_id": i + 1, "text": t} for i, t in enumerate([
            "You step into the room clutching your phone, heart pounding.",
            "Wait - here is the weird trick scientists found to fix it!",
            "Suddenly everything changes and you are dancing in celebration.",
            "You sit down slowly, exhausted, staring at the ceiling.",
        ])]
        ad.enrich_scenes_with_acting(scenes)
        beats = [{"text": s["text"]} for s in scenes]
        with tempfile.TemporaryDirectory() as td:
            ass = Path(td) / "c.ass"
            ass.write_text("[Events]\nDialogue: 0,0:00:00.00,0:00:01.00,ShortPop,,0,0,0,,HELLO\n", encoding="utf-8")
            report = qg.run_short_qa_gate(
                video_path=Path(td) / "missing.mp4",
                title="A Great Short Title #Shorts",
                description="A sufficiently long description for qa.",
                dry_run=True,
                beats=beats,
                scenes=scenes,
                captions_ass_path=ass,
            )
        checks = {c["check"]: c for c in report["checks"]}
        self.assertTrue(checks["short_script_humanity"]["passed"], checks["short_script_humanity"])
        self.assertTrue(checks["acting_anti_head_bob"]["passed"], checks["acting_anti_head_bob"])
        self.assertTrue(checks["ass_captions_non_empty"]["passed"])

    def test_cliche_beats_fail_humanity(self) -> None:
        import qa_gate as qg

        bad = [{"text": "Have you ever wondered about this fascinating journey into the mind?"} for _ in range(6)]
        report = qg.run_short_qa_gate(
            video_path=Path("missing.mp4"),
            title="A Great Short Title #Shorts",
            description="A sufficiently long description for qa.",
            dry_run=True,
            beats=bad,
        )
        check = {c["check"]: c for c in report["checks"]}["short_script_humanity"]
        self.assertFalse(check["passed"])


class LongFormAttemptTests(unittest.TestCase):
    def test_record_attempt_quarantines_and_pick_skips(self) -> None:
        import pick_next_topic as pnt

        with tempfile.TemporaryDirectory() as td:
            tf = Path(td) / "topics.json"
            tf.write_text(json.dumps({"topics": [{"slug": "ep-one", "title": "One", "status": "pending"}]}), encoding="utf-8")
            entry = None
            for _ in range(3):
                entry = pnt.record_topic_attempt(tf, "ep-one", error="boom")
            assert entry is not None
            self.assertEqual(entry["status"], "failed")

            tf.write_text(json.dumps({"topics": [
                {"slug": "ep-two", "title": "Two", "status": "pending", "attempts": 3},
                {"slug": "ep-three", "title": "Three", "status": "pending"},
            ]}), encoding="utf-8")
            _data, topics = pnt.load_topics_queue(tf)
            selected, _skipped, modified = pnt.select_next_unique_topic(topics, [])
            assert selected is not None
            self.assertEqual(selected["slug"], "ep-three")
            self.assertTrue(modified)
            self.assertEqual(topics[0]["status"], "failed")


if __name__ == "__main__":
    unittest.main()
