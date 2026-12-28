"""Integration tests for the curiosity-catalogue-v2 -> pipeline merge.

Covers: relaxed thumbnail size gate (regression from the 2026-12-26/27 upload
blocks), acting enrichment on the GH Actions frames path, closed-loop growth
signals in refill prompts, and Qwen3-TTS wiring guards in the Kaggle worker.
"""

from __future__ import annotations

import ast
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "kaggle_worker"))


def _record_factory():
    records: list[dict] = []

    def record(name: str, passed: bool, detail: str) -> None:
        records.append({"check": name, "passed": bool(passed), "detail": detail})

    return records, record


class ThumbnailGateTests(unittest.TestCase):
    def _make_png(self, path: Path, *, blank: bool = False) -> Path:
        from PIL import Image, ImageDraw

        img = Image.new("RGB", (1280, 720), (24, 92, 102))
        if not blank:
            draw = ImageDraw.Draw(img)
            draw.rectangle([56, 140, 760, 320], fill=(255, 230, 0))
            draw.rectangle([56, 350, 560, 470], fill=(255, 255, 255))
            draw.rectangle([800, 140, 1100, 470], fill=(230, 60, 60))
        img.save(path, format="PNG")
        return path

    def test_small_png_under_15kb_passes_when_not_blank(self) -> None:
        import qa_gate

        with tempfile.TemporaryDirectory() as td:
            png = self._make_png(Path(td) / "thumb.png")
            size = png.stat().st_size
            if not (2_000 <= size < 15_000):
                self.skipTest(f"rendered PNG is {size}B; cannot exercise the old 15KB-floor regression")
            records, record = _record_factory()
            qa_gate._check_thumbnail_quality(png, expected_size=(1280, 720), check_name="thumbnail_1280x720", record=record)
            self.assertEqual(len(records), 1)
            self.assertTrue(records[0]["passed"], records[0]["detail"])

    def test_blank_png_still_fails(self) -> None:
        import qa_gate

        with tempfile.TemporaryDirectory() as td:
            png = self._make_png(Path(td) / "blank.png", blank=True)
            records, record = _record_factory()
            qa_gate._check_thumbnail_quality(png, expected_size=(1280, 720), check_name="thumbnail_1280x720", record=record)
            self.assertEqual(len(records), 1)
            self.assertFalse(records[0]["passed"], records[0]["detail"])


class ActingEnrichmentTests(unittest.TestCase):
    def test_generate_frames_load_enriches_and_persists_acting(self) -> None:
        import generate_frames

        texts = [
            "Ever noticed why you cringe when you hear your own voice note?",
            "You step into the room, clutching your phone, heart pounding.",
            "Wait - here is the weird trick scientists found to fix it!",
            "Suddenly everything changes and you are dancing in celebration.",
        ]
        with tempfile.TemporaryDirectory() as td:
            proj = Path(td)
            scenes = [{"scene_id": i + 1, "prompt": "ink explainer scene", "text": t} for i, t in enumerate(texts)]
            (proj / "scenes_prompts.json").write_text(json.dumps({"scenes": scenes}), encoding="utf-8")

            entries, _seed, _path = generate_frames.load_or_create_scene_prompts(proj)

            self.assertTrue(all(isinstance(s.get("acting"), dict) for s in entries))
            on_disk = json.loads((proj / "scenes_prompts.json").read_text(encoding="utf-8"))
            self.assertTrue(all("acting" in s for s in on_disk["scenes"]))


class GrowthSignalsTests(unittest.TestCase):
    def test_growth_signals_feed_refill_prompt(self) -> None:
        import refill_queue

        with tempfile.TemporaryDirectory() as td:
            ideas = Path(td)
            (ideas / "latest_outliers.json").write_text(
                json.dumps({"outliers": [{"title": "Why Your Brain Hates Silence"}, {"title": "The 3AM Thought Spiral"}]}),
                encoding="utf-8",
            )
            (ideas / "latest_analytics.json").write_text(
                json.dumps({"top_videos": [{"video_title": "Why You Sound Smarter In Your Head"}]}),
                encoding="utf-8",
            )
            text = refill_queue.load_growth_signals_text(ideas_dir=ideas)
            self.assertIn("Why Your Brain Hates Silence", text)
            self.assertIn("Why You Sound Smarter In Your Head", text)

            prompt = refill_queue.build_ideas_prompt([], request_count=3, growth_signals=text)
            self.assertIn("CLOSED-LOOP GROWTH SIGNALS", prompt)
            self.assertIn("Why Your Brain Hates Silence", prompt)


class WorkerQwenWiringTests(unittest.TestCase):
    def test_qwen_path_wired_with_chatterbox_fallback(self) -> None:
        src = (ROOT / "kaggle_worker" / "worker.py").read_text(encoding="utf-8")
        ast.parse(src)
        self.assertIn("def _synthesize_audio_qwen3_cpu(", src)
        self.assertIn("_force_chatterbox", src)
        self.assertIn("synthesize_qwen3_tts", src)
        self.assertIn('get_tts_engine() == "qwen3_tts"', src)

    def test_default_tts_engine_stays_chatterbox(self) -> None:
        import voice_prosody

        self.assertEqual(voice_prosopy_engine := voice_prosody.get_tts_engine(), "chatterbox")


if __name__ == "__main__":
    unittest.main()
