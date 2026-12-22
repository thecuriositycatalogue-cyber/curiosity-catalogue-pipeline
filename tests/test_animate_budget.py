"""Unit and schema tests for dynamic animate budgeting and kaggle_worker skeleton."""

from __future__ import annotations

import json
from pathlib import Path
import py_compile
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import generate_frames as gf  # noqa: E402
import refill_queue as rq  # noqa: E402


def _make_scenes(count: int, *, animate_all: bool = True) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    actions = (
        "walking_in",
        "pointing_chart",
        "slumped_exhausted",
        "frantic_typing",
        "shocked_recoil",
        "talking_explain",
        "thinking_scratch",
    )
    scenes: list[dict[str, object]] = []
    beats: list[dict[str, object]] = []
    for i in range(1, count + 1):
        act = actions[(i - 1) % len(actions)]
        beats.append({"beat_id": i, "sentence_id": i, "action": act, "text": "word " * 20})
        scenes.append(
            {
                "scene_id": i,
                "beat_id": i,
                "filename": gf.format_scene_filename(i),
                "bg": "light",
                "prompt": f"simple pastel room with expressive stickman {act.replace('_', ' ')}",
                "animate": animate_all,
            }
        )
    return scenes, beats


class DynamicAnimateBudgetTests(unittest.TestCase):
    def test_1min_script_caps_at_1_animated_scene(self) -> None:
        self.assertEqual(gf.compute_max_animated(1.0), 1)
        self.assertEqual(gf.compute_max_animated(0.4), 1)  # floor at 1
        scenes, beats = _make_scenes(6, animate_all=True)
        validated, report = gf.enforce_animate_budget(scenes, estimated_duration_minutes=1.0, beats=beats)
        anim_indices = [i for i, sc in enumerate(validated) if sc["animate"]]
        self.assertEqual(len(anim_indices), 1)
        self.assertEqual(report["max_animated"], 1)
        self.assertEqual(report["flipped_to_false"], 5)
        self.assertTrue(all(isinstance(sc["animate"], bool) for sc in validated))

    def test_8min_script_caps_at_8_evenly_spaced_animated_scenes(self) -> None:
        self.assertEqual(gf.compute_max_animated(8.0), 8)
        scenes, beats = _make_scenes(48, animate_all=True)
        validated, report = gf.enforce_animate_budget(scenes, estimated_duration_minutes=8.0, beats=beats)
        anim_indices = [i for i, sc in enumerate(validated) if sc["animate"]]
        self.assertEqual(len(anim_indices), 8)
        self.assertEqual(report["max_animated"], 8)
        self.assertEqual(report["flipped_to_false"], 40)
        # Confirm spread across beginning, middle, and end (not clustered)
        self.assertLess(anim_indices[0], 8)
        self.assertGreater(anim_indices[-1], 39)

    def test_20min_script_caps_at_hard_limit_15(self) -> None:
        self.assertEqual(gf.compute_max_animated(20.0), 15)
        scenes, beats = _make_scenes(120, animate_all=True)
        validated, report = gf.enforce_animate_budget(scenes, estimated_duration_minutes=20.0, beats=beats)
        anim_indices = [i for i, sc in enumerate(validated) if sc["animate"]]
        self.assertEqual(len(anim_indices), 15)
        self.assertEqual(report["max_animated"], 15)
        self.assertEqual(report["flipped_to_false"], 105)
        self.assertLess(anim_indices[0], 10)
        self.assertGreater(anim_indices[-1], 108)

    def test_generate_prompts_from_beats_populates_animate_within_cap(self) -> None:
        _scenes, beats = _make_scenes(40, animate_all=False)
        payload = gf.generate_prompts_from_beats(beats, estimated_duration_minutes=8.0)
        self.assertEqual(payload["max_animated"], 8)
        self.assertTrue(all("animate" in sc and isinstance(sc["animate"], bool) for sc in payload["scenes"]))
        anim_count = sum(1 for sc in payload["scenes"] if sc["animate"])
        self.assertGreaterEqual(anim_count, 1)
        self.assertLessEqual(anim_count, 8)

    def test_refill_queue_normalize_enforces_animate_cap_and_mirrors_beats(self) -> None:
        sentences = []
        for i in range(1, 61):
            sentences.append(
                {
                    "act": min(5, 1 + (i - 1) // 12),
                    "sfx": None,
                    "text": f"Here is spoken sentence number {i} explaining how everyday brain habits work calmly.",
                    "beats": [
                        {
                            "action": "walking_in",
                            "prop_type": "path",
                            "label": f"MOVE {i}",
                            "scene_prompt": "simple sunny sidewalk with expressive stickman walking forward calmly",
                            "animate": True,
                        },
                        {
                            "action": "shocked_recoil",
                            "prop_type": "clock",
                            "label": f"WAIT {i}",
                            "scene_prompt": "simple pastel room with expressive stickman recoiling near a wall clock",
                            "animate": True,
                        },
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
        topic = {"slug": "demo-animate-cap", "title": "Demo Animate Cap", "hook": "h", "thumbnail_hook": "BRAIN LOOP?"}
        with tempfile.TemporaryDirectory() as tmp:
            script_payload, prompts_payload, _meta = rq.normalize_episode_package(topic, raw_ep, projects_dir=Path(tmp))
        max_anim = prompts_payload["max_animated"]
        self.assertEqual(max_anim, gf.compute_max_animated(prompts_payload["estimated_duration_minutes"]))
        self.assertLessEqual(sum(1 for sc in prompts_payload["scenes"] if sc["animate"]), max_anim)
        self.assertEqual(
            [bool(b["animate"]) for b in script_payload["beats"]],
            [bool(sc["animate"]) for sc in prompts_payload["scenes"]],
        )

    def test_kaggle_worker_metadata_and_dry_run_smoke(self) -> None:
        meta_path = REPO_ROOT / "kaggle_worker" / "kernel-metadata.json"
        worker_path = REPO_ROOT / "kaggle_worker" / "worker.py"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.assertEqual(meta["id"], "shivendradudhepatil/curiosity-render-worker")
        self.assertTrue(meta["enable_gpu"])
        self.assertTrue(meta["enable_internet"])
        self.assertTrue(meta["is_private"])
        py_compile.compile(str(worker_path), doraise=True)

        with tempfile.TemporaryDirectory() as tmp:
            in_dir = Path(tmp) / "in"
            out_dir = Path(tmp) / "out"
            in_dir.mkdir()
            scenes, _beats = _make_scenes(10, animate_all=False)
            scenes[2]["animate"] = True
            scenes[7]["animate"] = True
            scenes[0]["narration_text"] = "Test narration line for Orpheus worker."
            (in_dir / "scenes.json").write_text(
                json.dumps(
                    {
                        "style_lock": gf.VISUAL_BIBLE_BASE,
                        "estimated_duration_minutes": 4.0,
                        "scenes": scenes,
                    }
                ),
                encoding="utf-8",
            )
            proc = subprocess.run(
                [sys.executable, str(worker_path), "--input-dir", str(in_dir), "--output-dir", str(out_dir), "--dry-run"],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("animate=true: 2 | static: 8", proc.stdout)
            self.assertIn("tts=orpheus (tara)", proc.stdout)
            self.assertIn("stabilityai/stable-video-diffusion-img2vid-xt-1-1", proc.stdout)
            self.assertIn("enable_model_cpu_offload", proc.stdout)

    def test_svd_fallback_and_ffmpeg_loop_to_duration(self) -> None:
        sys.path.insert(0, str(REPO_ROOT / "kaggle_worker"))
        import worker as kaggle_worker

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            frames_dir = root / "frames"
            clips_dir = root / "clips"
            frames_dir.mkdir()
            scene = {"scene_id": 3, "filename": "scene_03.png", "animate": True, "duration_sec": 4.2}

            # When diffusers / SVD is unavailable, must fall back cleanly (empty dict, no crash)
            produced = kaggle_worker.generate_animated_clips(
                [scene, {"scene_id": 4, "filename": "scene_04.png", "animate": False}],
                frames_dir,
                clips_dir,
                dry_run=False,
            )
            self.assertEqual(produced, {})

            # When clip is missing, build_scene_ffmpeg_cmd must fall back to Ken Burns zoompan
            fallback_cmd = kaggle_worker.build_scene_ffmpeg_cmd(
                scene=scene,
                frame_path=frames_dir / "scene_03.png",
                clip_path=None,
                duration_sec=4.2,
                out_seg=root / "seg_003.mp4",
            )
            self.assertIn("zoompan=", " ".join(fallback_cmd))
            self.assertIn("-crf", fallback_cmd)
            self.assertIn("18", fallback_cmd)

            # When clip exists, build_scene_ffmpeg_cmd loops/trims cleanly at 1920x1080 Lanczos + unsharp + CRF 18
            fake_clip = clips_dir / "clip_03.mp4"
            clips_dir.mkdir(parents=True, exist_ok=True)
            fake_clip.write_bytes(b"mp4")
            anim_cmd = kaggle_worker.build_scene_ffmpeg_cmd(
                scene=scene,
                frame_path=frames_dir / "scene_03.png",
                clip_path=fake_clip,
                duration_sec=4.2,
                out_seg=root / "seg_003.mp4",
            )
            self.assertIn("-stream_loop", anim_cmd)
            self.assertIn("flags=lanczos", " ".join(anim_cmd))
            self.assertIn("unsharp=5:5:0.7:3:3:0.0", " ".join(anim_cmd))
            self.assertIn("4.200", anim_cmd)


if __name__ == "__main__":
    unittest.main()
