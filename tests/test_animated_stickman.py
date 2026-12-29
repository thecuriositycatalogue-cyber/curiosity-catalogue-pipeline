"""Animated-stickman-over-static-frame regression tests for render_video.py.

The 1-minute test previously generated FLUX stills and Ken-Burns panned them:
no character ever acted. These tests pin (a) acting-block -> canonical pose
mapping and (b) that the frame_image branch paints a static cover and draws
the stickman rig instead of calling the Ken-Burns path.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

try:
    import render_video
except Exception:  # pragma: no cover - deps absent in minimal envs
    render_video = None  # type: ignore[assignment]


@unittest.skipIf(render_video is None, "render_video deps unavailable")
class ActingMappingTests(unittest.TestCase):
    def test_recoiling_facepalm_acts_shocked(self) -> None:
        beat = {"text": "awkward", "acting": {"stance": "recoiling", "arm_right": "facepalm"}}
        self.assertEqual(render_video.normalize_action_tag(beat), "shocked_recoil")

    def test_slumped_and_walking_and_pointing(self) -> None:
        self.assertEqual(
            render_video.normalize_action_tag({"acting": {"stance": "slumped"}}),
            "slumped_exhausted",
        )
        self.assertEqual(
            render_video.normalize_action_tag({"acting": {"stance": "walking", "locomotion": "walk_in_left"}}),
            "walking_in",
        )
        self.assertEqual(
            render_video.normalize_action_tag({"acting": {"arm_right": "point_prop"}}),
            "pointing_chart",
        )

    def test_frame_branch_is_static_with_rig_not_ken_burns(self) -> None:
        src = (ROOT / "scripts" / "render_video.py").read_text(encoding="utf-8")
        start = src.index("# Priority 2:")
        end = src.index("# Priority 3:")
        branch = src[start:end]
        self.assertIn("_paint_static_cover", branch)
        self.assertIn("draw_stickman_rig", branch)
        self.assertNotIn("_render_ken_burns_frame(", branch)


if __name__ == "__main__":
    unittest.main()
