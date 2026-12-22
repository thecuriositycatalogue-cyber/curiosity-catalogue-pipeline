"""Tests for scripts/cf_cooldown.py and cloud_render.yml cooldown wiring."""

from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import cf_cooldown  # noqa: E402


class CloudflareCooldownTests(unittest.TestCase):
    def test_missing_cache_file_proceeds(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache_file = Path(tmp) / ".cache" / "last_cf_generation.txt"
            res = cf_cooldown.check_cooldown(cache_file)
            self.assertTrue(res["proceed"])
            self.assertEqual(res["reason"], "no_cache_file")

    def test_under_24_hours_blocks_with_hours_and_minutes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache_file = Path(tmp) / ".cache" / "last_cf_generation.txt"
            last_dt = datetime(2026, 12, 22, 0, 0, 0, tzinfo=timezone.utc)
            cf_cooldown.record_timestamp(cache_file, now=last_dt)

            now_dt = last_dt + timedelta(hours=10, minutes=15)
            res = cf_cooldown.check_cooldown(cache_file, now=now_dt)
            self.assertFalse(res["proceed"])
            self.assertEqual(res["reason"], "cooldown_active")
            self.assertEqual(res["remaining_hours"], 13)
            self.assertEqual(res["remaining_minutes"], 45)
            self.assertEqual(res["last_timestamp"], "2026-12-22T00:00:00Z")

    def test_force_bypasses_active_cooldown(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache_file = Path(tmp) / ".cache" / "last_cf_generation.txt"
            last_dt = datetime(2026, 12, 22, 0, 0, 0, tzinfo=timezone.utc)
            cf_cooldown.record_timestamp(cache_file, now=last_dt)

            res = cf_cooldown.check_cooldown(cache_file, force=True, now=last_dt + timedelta(hours=1))
            self.assertTrue(res["proceed"])
            self.assertEqual(res["reason"], "force_run")

    def test_over_24_hours_proceeds(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache_file = Path(tmp) / ".cache" / "last_cf_generation.txt"
            last_dt = datetime(2026, 12, 21, 8, 0, 0, tzinfo=timezone.utc)
            cf_cooldown.record_timestamp(cache_file, now=last_dt)

            res = cf_cooldown.check_cooldown(cache_file, now=last_dt + timedelta(hours=24, minutes=1))
            self.assertTrue(res["proceed"])
            self.assertEqual(res["reason"], "cooldown_elapsed")

    def test_cli_writes_github_output_and_exits_zero(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache_file = Path(tmp) / ".cache" / "last_cf_generation.txt"
            gh_out = Path(tmp) / "github_output.txt"
            cf_cooldown.record_timestamp(cache_file)
            rc = cf_cooldown.main([
                "check",
                "--cache-file",
                str(cache_file),
                "--github-output",
                str(gh_out),
            ])
            self.assertEqual(rc, 0)
            out_text = gh_out.read_text(encoding="utf-8")
            self.assertIn("proceed=false\n", out_text)
            self.assertIn("remaining_minutes=", out_text)

    def test_workflow_wires_cooldown_check_and_save_after_frames(self) -> None:
        wf = (REPO_ROOT / ".github" / "workflows" / "cloud_render.yml").read_text(encoding="utf-8")
        self.assertIn("force_run:", wf)
        self.assertIn(".cache/last_cf_generation.txt", wf)
        self.assertIn("actions/cache/restore@v4", wf)
        self.assertIn("actions/cache/save@v4", wf)
        self.assertIn("scripts/cf_cooldown.py check", wf)
        self.assertIn("scripts/cf_cooldown.py record", wf)


if __name__ == "__main__":
    unittest.main()
