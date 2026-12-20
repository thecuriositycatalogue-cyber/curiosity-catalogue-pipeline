"""Unit and render-smoke tests for the Zenn hand-drawn renderer, thumbnails, and audio pacing."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
import unittest

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import audio_mix  # noqa: E402
import build_audio  # noqa: E402
import hand_drawn as hd  # noqa: E402
import render_video  # noqa: E402
import thumbnail_builder  # noqa: E402


class HandDrawnAndRendererTests(unittest.TestCase):
    def test_stage_svg_has_no_act_pill(self) -> None:
        for stage in render_video.STAGE_PALETTES:
            for layout in render_video.SCENE_LAYOUTS:
                svg = render_video.build_stage_svg(stage, layout)
                self.assertNotIn("ACT ", svg)
                self.assertIn("radialGradient", svg)

    def test_layout_rotation_never_repeats_consecutive_beats(self) -> None:
        sample_beats = [
            {"beat_id": 1, "action": "frantic_typing", "prop_type": "desk", "label": "5:00 PM", "text": "Staring at a desk laptop."},
            {"beat_id": 2, "action": "shocked_recoil", "prop_type": "alarm", "label": "SHOCK", "text": "Instant panic alarm."},
            {"beat_id": 3, "action": "talking_explain", "prop_type": "seconds", "label": "47 SECONDS", "text": "Focus lasts 47 seconds."},
            {"beat_id": 4, "action": "pointing_chart", "prop_type": "bar_chart", "label": "RECOVERY", "text": "Compare the bar chart."},
            {"beat_id": 5, "action": "talking_explain", "prop_type": "if_then", "label": "MYTH VS FIX", "text": "Not laziness instead reset."},
            {"beat_id": 6, "action": "slumped_exhausted", "prop_type": "bucket", "label": "OVERFLOW", "text": "Giant stress bucket."},
            {"beat_id": 7, "action": "talking_explain", "prop_type": "card", "label": "STEP ONE", "text": "Another beat."},
            {"beat_id": 8, "action": "talking_explain", "prop_type": "card", "label": "STEP TWO", "text": "Next beat."},
        ]
        seen: list[str] = []
        prev: str | None = None
        for b in sample_beats:
            lay = render_video.infer_scene_layout(b, prev)
            self.assertIn(lay, render_video.SCENE_LAYOUTS)
            self.assertNotEqual(lay, prev)
            seen.append(lay)
            prev = lay
        self.assertEqual(set(seen), set(render_video.SCENE_LAYOUTS))

    def test_all_six_layout_overlays_render_and_smoke_segment_encodes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proj = Path(tmp) / "smoke"
            proj.mkdir(parents=True)
            beats = [
                {
                    "beat_id": idx,
                    "sentence_id": idx,
                    "start_sec": (idx - 1) * 0.4,
                    "duration_sec": 0.4,
                    "act": 1,
                    "speaker": "researcher" if idx % 2 == 0 else "narrator",
                    "stage": "stage_space_navy" if idx % 3 == 0 else "stage_white_grey",
                    "layout": lay,
                    "action": "shocked_recoil" if lay == "closeup_reaction" else "pointing_chart",
                    "prop_type": "coffee" if lay == "full_scene_action" else "bucket",
                    "label": "47 SECONDS" if lay == "big_stat" else "STRESS LOOP",
                    "text": "Smoke test beat for hand-drawn renderer.",
                }
                for idx, lay in enumerate(render_video.SCENE_LAYOUTS, start=1)
            ]
            enriched = render_video.prepare_assets_and_envelopes(proj, beats)
            self.assertEqual(len(enriched), 6)
            for item in enriched:
                self.assertNotIn("arrow_png", item)
                self.assertTrue(Path(item["overlay_png"]).exists())

            seg_dir = proj / "segments"
            seg_dir.mkdir(parents=True)
            seg_idx, seg_path, seg_dur, n_beats = render_video._render_segment_worker((1, enriched, str(seg_dir), 1))
            self.assertEqual(seg_idx, 1)
            self.assertEqual(n_beats, 6)
            self.assertGreater(seg_dur, 2.0)
            self.assertTrue(Path(seg_path).exists())
            self.assertGreater(Path(seg_path).stat().st_size, 5000)


class ThumbnailBuilderTests(unittest.TestCase):
    def test_headline_word_limit_enforced(self) -> None:
        self.assertEqual(thumbnail_builder.validate_headline_word_count("  WHY   CRY? "), "WHY CRY?")
        self.assertEqual(thumbnail_builder.validate_headline_word_count("BRAIN = MOUTH?"), "BRAIN = MOUTH?")
        self.assertEqual(thumbnail_builder.validate_headline_word_count("ONE TWO THREE FOUR"), "ONE TWO THREE FOUR")
        self.assertEqual(thumbnail_builder.validate_headline_word_count(""), "")
        with self.assertRaises(ValueError):
            thumbnail_builder.validate_headline_word_count("FIVE WORDS IS INVALID HERE")

    def test_project_thumbnails_render_1280x720_ink_explainer_bright_style(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            for slug in ("why-you-sound-smarter-in-your-head", "why-small-things-make-you-cry", "5-pm-brain-freeze"):
                proj_dir = Path(tmp) / slug
                pngs = thumbnail_builder.render_thumbnails_for_slug(
                    slug,
                    output_dir=out_dir,
                    project_dir=proj_dir,
                    use_ai=False,
                )
                self.assertEqual(len(pngs), 3)
                for p in pngs:
                    with Image.open(p) as im:
                        self.assertEqual(im.size, (1280, 720))
                        # Confirm bright full-bleed comic scene (NOT dark blue void)
                        mean_rgb = [
                            sum(ch) / float(len(ch))
                            for ch in zip(*im.resize((64, 36)).convert("RGB").getdata())
                        ]
                        overall_luma = 0.299 * mean_rgb[0] + 0.587 * mean_rgb[1] + 0.114 * mean_rgb[2]
                        self.assertGreater(overall_luma, 140.0, f"Thumbnail {p.name} looks too dark ({overall_luma:.1f})")
                        # Top-center band must contain strong contrast from bold outlined hook text
                        top_crop = im.crop((240, 20, 1040, 210)).convert("RGB")
                        extrema = top_crop.getextrema()
                        max_span = max(hi - lo for lo, hi in extrema)
                        self.assertGreater(max_span, 200, f"Top-center hook text lacks contrast in {p.name}")


class AudioPacingAndSfxTests(unittest.TestCase):
    def test_pop_sfx_is_suppressed_while_story_sfx_preserved(self) -> None:
        sfx_dir = REPO_ROOT / "assets/sfx"
        self.assertIsNone(audio_mix.resolve_sfx_file("pop", sfx_dir))
        self.assertIsNone(audio_mix.resolve_sfx_file("pop_in", sfx_dir))
        self.assertIsNone(audio_mix.resolve_sfx_file("callout", sfx_dir))
        self.assertEqual(audio_mix.resolve_sfx_file("whoosh", sfx_dir), sfx_dir / "whoosh.wav")
        self.assertEqual(audio_mix.resolve_sfx_file("thud", sfx_dir), sfx_dir / "thud.wav")
        self.assertEqual(audio_mix.resolve_sfx_file("ding", sfx_dir), sfx_dir / "ding.wav")

    def test_pause_padding_before_acts_and_big_reveals(self) -> None:
        self.assertEqual(
            build_audio.compute_lead_pause_sec({}, [{"layout": "full_scene_action"}], act=2, prev_act=1),
            0.65,
        )
        self.assertEqual(
            build_audio.compute_lead_pause_sec({}, [{"layout": "big_stat"}], act=1, prev_act=1),
            0.45,
        )
        self.assertEqual(
            build_audio.compute_lead_pause_sec({}, [{"sfx": "thud"}], act=1, prev_act=1),
            0.45,
        )
        self.assertEqual(
            build_audio.compute_lead_pause_sec({}, [{"layout": "full_scene_action", "sfx": "pop"}], act=1, prev_act=1),
            0.0,
        )
        self.assertIsNone(build_audio._sanitize_beat_sfx("pop", 0))
        self.assertIsNone(build_audio._sanitize_beat_sfx("thud", 1))
        self.assertEqual(build_audio._sanitize_beat_sfx("thud", 0), "thud")


if __name__ == "__main__":
    unittest.main()
