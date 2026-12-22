"""Unit tests for Orpheus inline emotion tags, strip_emotion_tags(), and Kaggle Orpheus fallback."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "kaggle_worker"))

import audio_mix  # noqa: E402
import build_audio  # noqa: E402
import generate_captions  # noqa: E402
import generate_frames as gf  # noqa: E402
import refill_queue as rq  # noqa: E402
import worker as kaggle_worker  # noqa: E402


class _FakeKokoro:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def create(self, text: str, voice: str, speed: float, lang: str = "en-us") -> tuple[np.ndarray, int]:
        self.calls.append({"text": text, "voice": voice, "speed": speed, "lang": lang})
        sr = 24000
        t = np.linspace(0.0, 0.3, int(sr * 0.3), endpoint=False, dtype=np.float32)
        return 0.05 * np.sin(2.0 * np.pi * 220.0 * t), sr


class EmotionTagsAndOrpheusTests(unittest.TestCase):
    def test_strip_emotion_tags_removes_all_supported_tags_cleanly(self) -> None:
        sample = (
            "<chuckle> Funny enough, your brain <SIGH> forgets names. "
            "Then <gasp> you remember at midnight! <laugh> Classic, <groan> really."
        )
        expected = "Funny enough, your brain forgets names. Then you remember at midnight! Classic, really."
        self.assertEqual(build_audio.strip_emotion_tags(sample), expected)
        self.assertEqual(audio_mix.strip_emotion_tags(sample), expected)
        self.assertEqual(generate_captions.strip_emotion_tags(sample), expected)
        self.assertEqual(kaggle_worker.strip_emotion_tags(sample), expected)

    def test_kokoro_tts_never_receives_raw_emotion_tags(self) -> None:
        raw = "<sigh> Wait a second <gasp>, why did I say that? <chuckle>"
        cleaned, _cues = build_audio.extract_inline_cues(raw)
        self.assertNotIn("<", cleaned)
        self.assertEqual(cleaned, "Wait a second, why did I say that?")

        fake = _FakeKokoro()
        with tempfile.TemporaryDirectory() as tmp:
            build_audio.ensure_sentence_wav(
                audio_dir=Path(tmp),
                idx=1,
                text=raw,
                engine="kokoro",
                voice="af_heart",
                speed=1.0,
                kokoro_engine=fake,
            )
        self.assertEqual(fake.calls[0]["text"], "Wait a second, why did I say that?")
        self.assertEqual(fake.calls[0]["voice"], "af_heart")

    def test_ass_captions_never_display_raw_emotion_tags(self) -> None:
        words = [
            generate_captions.WordTiming("<chuckle>", 0.0, 0.1),
            generate_captions.WordTiming("Funny", 0.1, 0.4),
            generate_captions.WordTiming("<sigh>enough", 0.4, 0.8),
        ]
        ass = generate_captions.build_ass_document(words)
        for tag in ("<chuckle>", "<sigh>", "<gasp>", "<laugh>", "<groan>"):
            self.assertNotIn(tag, ass.lower())
        self.assertIn("FUNNY", ass)
        self.assertIn("ENOUGH", ass)

    def test_refill_queue_preserves_emotion_tags_in_scenes_for_orpheus(self) -> None:
        sentences = []
        for i in range(1, 61):
            text = (
                "<sigh> Here is sentence number 1 explaining why your brain freezes."
                if i == 1
                else f"Here is sentence number {i} explaining everyday human habits calmly."
            )
            sentences.append(
                {
                    "act": min(5, 1 + (i - 1) // 12),
                    "sfx": None,
                    "text": text,
                    "beats": [
                        {"action": "thinking_scratch", "prop_type": "clock", "label": "TAG", "scene_prompt": "simple pastel room with stickman thinking"},
                        {"action": "pointing_chart", "prop_type": "chart", "label": "DATA", "scene_prompt": "simple pastel studio with stickman pointing"},
                    ],
                }
            )
        raw_ep = {
            "sentences": sentences,
            "metadata": {
                "description_hook": "Brain habit hook line one.\nEvolutionary psychology line two.",
                "chapters": [{"timestamp": "00:00", "title": "Intro", "match": "sentence number 1"}],
                "description_body": "Body text.",
                "tags": ["human psychology", "The Curiosity Catalogue"],
                "target_queries": ["brain habit", "evolutionary psychology", "calm habits"],
                "playlist": "Human Behavior",
                "comment_hook": "What do you think?",
                "ab_variants": [
                    {"variant": "A", "title": "Demo", "headline": "BRAIN LOOP?"},
                    {"variant": "B", "title": "Demo B", "headline": "WHY WAIT?"},
                    {"variant": "C", "title": "Demo C", "headline": "NOT FAULT"},
                ],
            },
        }
        topic = {"slug": "demo-orpheus", "title": "Demo Orpheus", "hook": "h", "thumbnail_hook": "BRAIN LOOP?"}
        with tempfile.TemporaryDirectory() as tmp:
            script_payload, prompts_payload, _meta = rq.normalize_episode_package(topic, raw_ep, projects_dir=Path(tmp))
        self.assertIn("<sigh>", script_payload["sentences"][0]["text"])
        self.assertIn("<sigh>", prompts_payload["scenes"][0]["narration_text"])
        self.assertIn("<sigh>", kaggle_worker.collect_narration_beats(prompts_payload["scenes"])[0])
        self.assertIn("<chuckle>", rq.build_episode_prompt(topic))
        self.assertIn("<groan>", rq.build_episode_prompt(topic))

    def test_kaggle_worker_orpheus_dry_run_and_kokoro_fallback(self) -> None:
        worker_path = REPO_ROOT / "kaggle_worker" / "worker.py"
        with tempfile.TemporaryDirectory() as tmp:
            in_dir = Path(tmp) / "in"
            out_dir = Path(tmp) / "out"
            in_dir.mkdir()
            (in_dir / "master_audio.wav").write_bytes(b"RIFF")
            (in_dir / "scenes.json").write_text(
                json.dumps(
                    {
                        "style_lock": gf.VISUAL_BIBLE_BASE,
                        "estimated_duration_minutes": 1.0,
                        "scenes": [
                            {
                                "scene_id": 1,
                                "beat_id": 1,
                                "filename": "scene_01.png",
                                "prompt": "simple pastel room with stickman thinking",
                                "narration_text": "<chuckle> This is a tagged line for Orpheus.",
                                "animate": False,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            proc = subprocess.run(
                [
                    sys.executable,
                    str(worker_path),
                    "--input-dir", str(in_dir),
                    "--output-dir", str(out_dir),
                    "--tts-backend", "orpheus",
                    "--dry-run",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("canopylabs/orpheus-3b-0.1-ft", proc.stdout)
            self.assertIn("voice=tara", proc.stdout)
            self.assertIn("repetition_penalty=1.1", proc.stdout)
            self.assertIn("Audio backend selected: orpheus_dry_run", proc.stdout)

            # Without --dry-run on CPU/no orpheus package, must fall back cleanly to Kokoro master_audio.wav
            chosen, mode = kaggle_worker.synthesize_audio_orpheus(
                [{"narration_text": "<sigh> Test fallback."}],
                out_dir / "orpheus.wav",
                fallback_wav=in_dir / "master_audio.wav",
                dry_run=False,
            )
            self.assertEqual(mode, "kokoro_fallback")
            self.assertEqual(chosen, in_dir / "master_audio.wav")


if __name__ == "__main__":
    unittest.main()
