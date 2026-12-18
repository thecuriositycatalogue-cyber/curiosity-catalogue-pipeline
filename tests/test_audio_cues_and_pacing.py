"""Unit and smoke tests for optional non-verbal SFX cues and per-beat speech pacing."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import audio_mix  # noqa: E402
import build_audio  # noqa: E402


class _FakeKokoro:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def create(self, text: str, voice: str, speed: float, lang: str = "en-us") -> tuple[np.ndarray, int]:
        self.calls.append({"text": text, "voice": voice, "speed": speed, "lang": lang})
        sr = 24000
        # Generate 0.4s quiet sine tone (large enough > 1024 bytes WAV)
        t = np.linspace(0.0, 0.4, int(sr * 0.4), endpoint=False, dtype=np.float32)
        return 0.05 * np.sin(2.0 * np.pi * 220.0 * t), sr


class AudioCuesAndPacingTests(unittest.TestCase):
    def test_manifest_exists_with_required_cues(self) -> None:
        manifest = audio_mix.load_sfx_manifest(REPO_ROOT / "assets/sfx")
        cues = manifest.get("cues") or {}
        for key in ("sigh", "inhale", "chuckle", "pause_beat", "none"):
            self.assertIn(key, cues)
        self.assertGreaterEqual(manifest["defaults"]["gain_db"], -22.0)
        self.assertLessEqual(manifest["defaults"]["gain_db"], -18.0)
        self.assertEqual(manifest["defaults"]["fade_ms"], 20)

    def test_bracketed_cues_are_stripped_before_kokoro_tts(self) -> None:
        cleaned, found = build_audio.extract_inline_cues(
            "  [inhale] Wait a second [pause] — that email? [SIGH] , honestly [chuckle]!"
        )
        self.assertEqual(cleaned, "Wait a second — that email?, honestly!")
        self.assertEqual(found, ["inhale", "pause_beat", "sigh", "chuckle"])
        self.assertEqual(audio_mix.strip_inline_cues("[sigh] Hello [inhale] world."), "Hello world.")

        fake_kokoro = _FakeKokoro()
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = build_audio.ensure_sentence_wav(
                audio_dir=Path(tmp),
                idx=1,
                text="[sigh] Nobody tells you this [chuckle].",
                engine="kokoro",
                voice="am_michael",
                speed=1.05,
                kokoro_engine=fake_kokoro,
            )
            self.assertTrue(wav_path.exists())
        self.assertEqual(len(fake_kokoro.calls), 1)
        self.assertEqual(fake_kokoro.calls[0]["text"], "Nobody tells you this.")
        self.assertEqual(fake_kokoro.calls[0]["speed"], 1.05)

    def test_per_beat_speed_defaults_overrides_and_clamping(self) -> None:
        self.assertEqual(build_audio.resolve_beat_speed({}, [{}], default_speed=1.0), 1.0)
        self.assertEqual(build_audio.resolve_beat_speed({}, [{"speed": 1.06}], default_speed=1.0), 1.06)
        self.assertEqual(build_audio.resolve_beat_speed({"speed": 0.94}, [{}], default_speed=1.0), 0.94)
        self.assertEqual(build_audio.resolve_beat_speed({}, [{"speed": 2.5}], default_speed=1.0), 1.35)
        self.assertEqual(build_audio.resolve_beat_speed({}, [{"speed": 0.4}], default_speed=1.0), 0.75)

    def test_auto_speed_and_sfx_cue_tagging_when_omitted(self) -> None:
        # Hook beats (first 2 beats) auto-tag to 1.05; explicit speed still wins.
        self.assertEqual(
            build_audio.resolve_beat_speed({"text": "Opening line."}, [{"beat_id": 1}], default_speed=1.0),
            1.05,
        )
        self.assertEqual(
            build_audio.resolve_beat_speed({"text": "Second hook beat."}, [{"beat_id": 2}], default_speed=1.0),
            1.05,
        )
        self.assertEqual(
            build_audio.resolve_beat_speed({"text": "Opening line."}, [{"beat_id": 1, "speed": 0.98}], default_speed=1.0),
            0.98,
        )

        # Reveal/punchline beats auto-tag to 0.95; ordinary beats stay at 1.0.
        self.assertEqual(
            build_audio.resolve_beat_speed({"text": "Here's why your brain stalls."}, [{"beat_id": 5}], default_speed=1.0),
            0.95,
        )
        self.assertEqual(
            build_audio.resolve_beat_speed({"text": "The truth is much simpler."}, [{"beat_id": 6}], default_speed=1.0),
            0.95,
        )
        self.assertEqual(
            build_audio.resolve_beat_speed({"text": "Turns out cortisol drops."}, [{"beat_id": 7}], default_speed=1.0),
            0.95,
        )
        self.assertEqual(
            build_audio.resolve_beat_speed({"text": "Why does one email stop you?"}, [{"beat_id": 8}], default_speed=1.0),
            0.95,
        )
        self.assertEqual(
            build_audio.resolve_beat_speed({"text": "You already know the answer."}, [{"beat_id": 9}], default_speed=1.0),
            1.0,
        )

        # Auto SFX cue tagging matches keywords cleanly and respects explicit "none".
        self.assertEqual(
            build_audio.resolve_unit_sfx_cues({"text": "You feel exhausted and drained by 5 PM."}, [{"beat_id": 4}], []),
            [("sigh", "auto")],
        )
        self.assertEqual(
            build_audio.resolve_unit_sfx_cues({"text": "Funny enough, your brain loves shortcuts."}, [{"beat_id": 8}], []),
            [("chuckle", "auto")],
        )
        self.assertEqual(
            build_audio.resolve_unit_sfx_cues({"text": "Wait—here's the catch nobody mentions."}, [{"beat_id": 12}], []),
            [("pause_beat", "auto")],
        )
        self.assertEqual(
            build_audio.resolve_unit_sfx_cues({"text": "Just a normal calm sentence."}, [{"beat_id": 16}], []),
            [],
        )
        self.assertEqual(
            build_audio.resolve_unit_sfx_cues(
                {"text": "You are tired and burned out."}, [{"beat_id": 20, "sfx_cue": "none"}], []
            ),
            [],
        )
        # Explicit sfx_cue overrides auto-tagging.
        self.assertEqual(
            build_audio.resolve_unit_sfx_cues(
                {"text": "Ironically, you feel tired."}, [{"beat_id": 24, "sfx_cue": "inhale"}], []
            ),
            [("inhale", "sfx_cue")],
        )

    def test_audio_cues_payload_and_hard_cap(self) -> None:
        raw_cues = [
            {"cue": "pause_beat", "beat_id": 1, "timestamp_ms": 0},
            {"cue": "sigh", "beat_id": 2, "timestamp_ms": 1250},
            {"cue": "chuckle", "beat_id": 3, "timestamp_ms": 2400},  # capped (<4 beats after 2)
            {"cue": "inhale", "beat_id": 5, "timestamp_ms": 4800},   # capped (<4 beats after 2)
            {"cue": "chuckle", "beat_id": 6, "timestamp_ms": 6200},  # allowed (6 - 2 == 4)
        ]
        filtered = audio_mix.filter_nonverbal_cues(raw_cues, min_beat_gap=4)
        self.assertEqual([(c["beat_id"], c["cue"]) for c in filtered], [(2, "sigh"), (6, "chuckle")])

        payload = build_audio.build_audio_cues_payload("demo", raw_cues, default_speed=1.0, sfx_dir=REPO_ROOT / "assets/sfx")
        self.assertEqual(payload["slug"], "demo")
        self.assertEqual(payload["cue_count"], 5)
        self.assertEqual(payload["cues"][1]["timestamp_ms"], 1250)

    def test_missing_sfx_files_fall_back_gracefully_and_mix_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sfx_dir = root / "sfx"
            sfx_dir.mkdir()
            (sfx_dir / "manifest.json").write_text(
                (REPO_ROOT / "assets/sfx/manifest.json").read_text(encoding="utf-8"),
                encoding="utf-8",
            )

            # Missing sigh clip must return None cleanly (no exception).
            missing_path, gain_db, fade_ms = audio_mix.resolve_sfx_cue_file("sigh", sfx_dir)
            self.assertIsNone(missing_path)
            self.assertEqual(gain_db, -20.0)
            self.assertEqual(fade_ms, 20)

            # Add one real synthetic sigh.wav while leaving inhale.wav missing.
            sr = 24000
            t_sigh = np.linspace(0.0, 0.25, int(sr * 0.25), endpoint=False, dtype=np.float32)
            sf.write(str(sfx_dir / "sigh.wav"), 0.08 * np.sin(2.0 * np.pi * 180.0 * t_sigh), sr)

            t_narr = np.linspace(0.0, 2.0, sr * 2, endpoint=False, dtype=np.float32)
            narr_wav = root / "narration.wav"
            sf.write(str(narr_wav), 0.12 * np.sin(2.0 * np.pi * 260.0 * t_narr), sr)

            beats_json = root / "beats.json"
            beats_json.write_text(json.dumps({"beats": [{"beat_id": 1, "start_sec": 0.0}]}), encoding="utf-8")

            cues_json = root / "audio_cues.json"
            cues_json.write_text(
                json.dumps(
                    {
                        "slug": "smoke",
                        "cues": [
                            {"cue": "sigh", "beat_id": 2, "timestamp_ms": 300},
                            {"cue": "inhale", "beat_id": 6, "timestamp_ms": 1100},  # missing file
                        ],
                    }
                ),
                encoding="utf-8",
            )

            out_wav = root / "master_audio.wav"
            result = audio_mix.mix_beats_audio(
                narr_wav,
                beats_json,
                out_wav,
                sfx_dir=sfx_dir,
                audio_cues_json=cues_json,
            )
            self.assertTrue(result.exists())
            self.assertAlmostEqual(audio_mix.probe_duration(result), 2.0, delta=0.15)


if __name__ == "__main__":
    unittest.main()
