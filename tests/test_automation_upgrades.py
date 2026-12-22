"""Unit tests for automation upgrades: metadata.json, generate_frames, and hybrid rendering."""

from __future__ import annotations

from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock
from urllib import error as urllib_error

from googleapiclient.errors import HttpError
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import generate_frames  # noqa: E402
import render_video  # noqa: E402
import set_thumbnail  # noqa: E402
import upload_youtube  # noqa: E402


def _make_png_bytes(width: int = 1280, height: int = 720, color: tuple[int, int, int] = (250, 246, 238)) -> bytes:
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


class MetadataAndUploadTests(unittest.TestCase):
    def test_set_thumbnail_accepts_image_path_keyword(self) -> None:
        youtube = MagicMock()
        youtube.thumbnails.return_value.set.return_value.execute.return_value = {"items": []}
        with tempfile.TemporaryDirectory() as tmp:
            thumb = Path(tmp) / "thumb_A.png"
            thumb.write_bytes(_make_png_bytes(320, 180))
            res = set_thumbnail.set_thumbnail(youtube, "VID_X", image_path=thumb)
        self.assertEqual(res["status"], "uploaded")
        self.assertEqual(res["video_id"], "VID_X")

    def test_all_three_project_metadata_files_pass_yt_seo_checks(self) -> None:
        slugs = (
            "5-pm-brain-freeze",
            "why-small-things-make-you-cry",
            "quietest-person-in-the-room",
        )
        for slug in slugs:
            meta_path = REPO_ROOT / "projects" / slug / "metadata.json"
            self.assertTrue(meta_path.exists(), f"Missing {meta_path}")
            raw = json.loads(meta_path.read_text(encoding="utf-8"))
            self.assertIn("target_queries", raw)
            self.assertEqual(len(raw["target_queries"]), 3)
            self.assertLessEqual(len(raw["title"]), 100)
            self.assertLessEqual(len(raw["tags"]), 15)
            joined_tags = ",".join(raw["tags"])
            self.assertLess(len(joined_tags), 500, f"Tags exceed 500 chars for {slug}")

            # yt-seo query test: every query word appears in title + first 2 description lines
            first_two_lines = " ".join(raw["description_hook"].splitlines()[:2])
            haystack = f"{raw['title']} {first_two_lines}".lower()
            for q in raw["target_queries"]:
                for word in q.lower().split():
                    self.assertIn(word, haystack, f"Query word {word!r} missing from title/hook in {slug}")

            # Ensure load_project_metadata parses and syncs cleanly
            srt_path = REPO_ROOT / "output" / f"{slug}_captions.srt"
            loaded = upload_youtube.load_project_metadata(
                meta_path,
                captions_path=srt_path if srt_path.exists() else None,
            )
            self.assertEqual(loaded["title"], raw["title"])
            self.assertIn("Chapters:\n00:00 ", loaded["description"])
            self.assertEqual(loaded["first_comment"], raw["comment_hook"])
            self.assertLess(len(",".join(loaded["tags"])), 500)

    def test_srt_chapter_sync_snaps_timestamp(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            srt = Path(tmp) / "caps.srt"
            srt.write_text(
                "1\n00:00:00,000 --> 00:00:04,000\nWelcome to the test.\n\n"
                "2\n00:02:13,500 --> 00:02:18,000\nHere is the dopamine prediction trap.\n",
                encoding="utf-8",
            )
            chapters = [
                {"timestamp": "00:00", "title": "Intro", "match": "Welcome"},
                {"timestamp": "01:59", "title": "Dopamine Trap", "match": "dopamine prediction"},
            ]
            lines = upload_youtube.sync_chapters_with_srt(chapters, srt)
        self.assertEqual(lines, ["00:00 Intro", "02:14 Dopamine Trap"])

    def test_resolve_assets_prefers_thumb_a_and_finds_metadata_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_dir = root / "output"
            proj_dir = root / "projects" / "demo"
            out_dir.mkdir(parents=True)
            proj_dir.mkdir(parents=True)
            (out_dir / "demo_final.mp4").write_bytes(b"mp4")
            (out_dir / "demo_thumb_A.png").write_bytes(b"pngA")
            (out_dir / "demo_thumbnail.png").write_bytes(b"pngGeneric")
            (proj_dir / "metadata.json").write_text('{"title": "Demo"}', encoding="utf-8")

            args = SimpleNamespace(
                slug="demo",
                output_dir=out_dir,
                video=None,
                thumbnail=None,
                captions=None,
                package=None,
                metadata=None,
            )
            assets = upload_youtube.resolve_assets(args)
            self.assertEqual(assets["thumbnail"], out_dir / "demo_thumb_A.png")
            self.assertEqual(assets["metadata"], proj_dir / "metadata.json")

    def test_post_first_comment_includes_studio_pin_note(self) -> None:
        youtube = MagicMock()
        youtube.commentThreads.return_value.insert.return_value.execute.return_value = {"id": "CMT_1"}
        res = upload_youtube.post_first_comment(youtube, "VID_1", "What do you think?")
        self.assertEqual(res["status"], "posted")
        self.assertIn("YouTube Studio", res["pin_note"])

    def test_video_already_in_playlist_400_handled(self) -> None:
        youtube = MagicMock()
        youtube.playlists.return_value.list.return_value.execute.return_value = {
            "items": [{"id": "PL_1", "snippet": {"title": "Brain & Focus"}}]
        }
        payload = {
            "error": {
                "code": 400,
                "message": "Video already in playlist",
                "errors": [{"reason": "videoAlreadyInPlaylist", "message": "Video already in playlist"}],
            }
        }
        resp = SimpleNamespace(status=400, reason="videoAlreadyInPlaylist")
        youtube.playlistItems.return_value.insert.return_value.execute.side_effect = HttpError(
            resp, json.dumps(payload).encode("utf-8")
        )
        res = upload_youtube.ensure_playlist_and_link(youtube, "Brain & Focus", "VID_1")
        self.assertEqual(res["status"], "already_linked")


class GenerateFramesTests(unittest.TestCase):
    def test_visual_bible_prefix_light_and_dark(self) -> None:
        light = generate_frames.build_visual_prompt(
            "stickman at desk against a bright crisp white background, visual concept: FOCUS, tiny floating speech bubble, giant bouncing thought bubble",
            bg_mode="light",
        )
        dark = generate_frames.build_visual_prompt("stickman in bed with flat dark blue background", bg_mode="dark")
        for prompt in (light, dark):
            self.assertIn("clean minimalist 2D hand-drawn explainer comic illustration", prompt)
            self.assertIn("thick black ink outlines", prompt)
            self.assertIn("flat solid warm colors", prompt)
            self.assertIn("soft sky blue #89DCFF", prompt)
            self.assertIn("ONE simple logical flat-colored setting per scene", prompt)
            self.assertIn("NO cluttered object mashups", prompt)
            self.assertIn("NO floating thought bubbles", prompt)
            self.assertIn("expressive round-head stickman character", prompt)
            self.assertNotIn("#152238", prompt)
            self.assertNotIn("#FFFFFF", prompt)
            self.assertNotIn("#FAF6EE", prompt)
            self.assertIn("NO plain white void background", prompt)
            self.assertIn("NO dark blue background shifts", prompt)
            self.assertIn(
                "NO text, NO words, NO letters, NO numbers, NO speech bubbles, NO captions inside the illustration.",
                prompt,
            )
            self.assertIn("no 3D, no shading, no watermark", prompt)
        self.assertNotIn("visual concept:", light.lower())
        self.assertNotIn("speech bubble", light.lower().replace("no speech bubbles", ""))
        self.assertNotIn("thought bubble", light.lower().replace("no floating thought bubbles", ""))
        self.assertNotIn("crisp white background", light.lower())
        self.assertNotIn("dark blue background", dark.lower().replace("no dark blue background", ""))

    def test_single_consistent_narrator_voice_and_universal_scripts(self) -> None:
        import re
        import build_audio

        # Narrator, scientific explanations, and monologue quotes must stay locked to one consistent voice (af_heart).
        for spk in ("narrator", "researcher", "study", "expert", "quote", "quote_male", "female", "heart", "fenrir", "adam"):
            self.assertEqual(
                build_audio.resolve_voice_for_speaker(spk, "kokoro", "af_heart"),
                "af_heart",
                f"Expected speaker {spk!r} locked to af_heart",
            )
        # Explicit dialogue tags still support a secondary voice.
        self.assertEqual(build_audio.resolve_voice_for_speaker("dialogue", "kokoro", "af_heart"), "af_bella")
        self.assertEqual(build_audio.resolve_voice_for_speaker("dialogue_quote", "kokoro", "af_heart"), "af_bella")

        # Zero explicit America/Americans/American/US references AND Write-for-the-Ear TTS hygiene across all scripts.
        pat = re.compile(r"\b(America|Americans|American|United States|USA|U\.S\.|US)\b")
        tts_pat = re.compile(r"\d|[:;()/&+=±×$%#@\"\u201c\u201d]|\b(?:e\.g\.|i\.e\.|etc\.|vs\.?|dr\.|mr\.|mrs\.|ms\.|approx\.|a\.m\.|p\.m\.|AM|PM)\b")
        for script_path in sorted((REPO_ROOT / "projects").glob("*/script.json")):
            data = json.loads(script_path.read_text(encoding="utf-8"))
            for s in data.get("sentences", []):
                txt = str(s.get("text", ""))
                self.assertIsNone(pat.search(txt), f"Region hit in {script_path}: {txt}")
                self.assertIsNone(tts_pat.search(txt), f"Raw TTS trigger in {script_path} S{s['sentence_id']}: {txt}")
            for b in data.get("beats", []):
                txt = str(b.get("text", ""))
                self.assertIsNone(pat.search(txt), f"Region hit in {script_path}: {txt}")
                self.assertIsNone(tts_pat.search(txt), f"Raw TTS trigger in {script_path} B{b['beat_id']}: {txt}")

        # Verify Write for the Ear rule is locked into Gemini's script-generation prompt.
        refill_text = (REPO_ROOT / "scripts" / "refill_queue.py").read_text(encoding="utf-8")
        self.assertIn("Write for the Ear (Kokoro-ONNX)", refill_text)
        self.assertIn("ten fifteen in the morning", refill_text)

        # All scenes_prompts.json files must be locked to clean single-setting colored scenes with zero voids/bubbles/text cues.
        bad_prompt_pat = re.compile(
            r"\b(speech bubble|thought bubble|cloud bubble|visual concept:|#152238|#FFFFFF|#FAF6EE|dark blue|midnight[- ]navy|white background|off-white backdrop|white void|stark white space|cozy colored flat comic room background)\b",
            re.IGNORECASE,
        )
        for prompts_path in sorted((REPO_ROOT / "projects").glob("*/scenes_prompts.json")):
            pdata = json.loads(prompts_path.read_text(encoding="utf-8"))
            self.assertEqual(pdata.get("style_lock"), generate_frames.VISUAL_BIBLE_BASE)
            for sc in pdata.get("scenes", []):
                self.assertEqual(sc.get("bg"), "light", f"Dark bg remaining in {prompts_path} scene {sc['scene_id']}")
                self.assertIsNone(bad_prompt_pat.search(str(sc.get("prompt", ""))), f"Bad phrase in {prompts_path}: {sc['prompt']}")

    def test_deterministic_project_seed_and_non_16_9_rejection(self) -> None:
        p1 = Path("/tmp/demo-episode")
        p2 = Path("/tmp/other-episode")
        self.assertEqual(generate_frames.derive_project_seed(p1), generate_frames.derive_project_seed(p1))
        self.assertNotEqual(generate_frames.derive_project_seed(p1), generate_frames.derive_project_seed(p2))
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "bad.png"
            # Square image must be rejected as non-16:9
            with self.assertRaises(ValueError):
                generate_frames._decode_and_save_png(_make_png_bytes(512, 512), dest, 1280, 720)
            self.assertFalse(dest.exists())
            # Corrupt bytes must be rejected
            with self.assertRaises(Exception):
                generate_frames._decode_and_save_png(b"not-an-image-payload" * 30, dest, 1280, 720)
            self.assertFalse(dest.exists())

    def test_mid_video_failure_reuses_previous_valid_frame(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proj = Path(tmp) / "reuse-ep"
            proj.mkdir(parents=True)
            beats = [
                {"beat_id": 1, "stage": "stage_white_grey", "text": "Good frame."},
                {"beat_id": 2, "stage": "stage_white_grey", "text": "Bad frame."},
            ]
            (proj / "beats.json").write_text(json.dumps({"beats": beats}), encoding="utf-8")
            good_bytes = _make_png_bytes(1280, 720, (250, 246, 238))
            timeouts: list[float] = []

            def fake_opener(req: object, timeout: float = 25.0) -> _FakeHTTPResponse:
                timeouts.append(timeout)
                url = getattr(req, "full_url", str(req))
                if "Bad%20frame" in url:
                    raise urllib_error.HTTPError(url, 503, "Service Unavailable", {}, None)
                return _FakeHTTPResponse(good_bytes, status=200)

            summary = generate_frames.generate_frames_for_project(
                proj,
                base_backoff_sec=0.0,
                delay_sec=0.0,
                fallback_on_error=True,
                opener=fake_opener,
                sleep_fn=lambda _: None,
            )
            self.assertEqual(summary["downloaded"], 1)
            self.assertEqual(summary["reused_prev_frame"], 1)
            self.assertEqual(summary["fallback_svg"], 0)
            self.assertTrue(all(t == 25.0 for t in timeouts))
            # 1 attempt for scene_01 + 2 retry attempts (default cap) for scene_02
            self.assertEqual(len(timeouts), 3)
            f1 = proj / "frames" / "scene_01.png"
            f2 = proj / "frames" / "scene_02.png"
            self.assertTrue(f1.exists())
            self.assertTrue(f2.exists())
            self.assertEqual(f1.read_bytes(), f2.read_bytes())
            self.assertEqual(summary["results"][1]["status"], "reused_prev_frame")
            self.assertEqual(summary["results"][1]["source_frame"], "scene_01.png")
            self.assertEqual(summary["seed"], generate_frames.derive_project_seed(proj))

    def test_frame_zero_failure_falls_back_to_svg_without_crashing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proj = Path(tmp) / "frame0-fallback"
            proj.mkdir(parents=True)
            beats = [
                {"beat_id": 1, "stage": "stage_white_grey", "text": "Bad opening."},
                {"beat_id": 2, "stage": "stage_white_grey", "text": "Good second."},
            ]
            (proj / "beats.json").write_text(json.dumps({"beats": beats}), encoding="utf-8")
            good_bytes = _make_png_bytes(1280, 720, (250, 246, 238))

            def fake_opener(req: object, timeout: float = 25.0) -> _FakeHTTPResponse:
                url = getattr(req, "full_url", str(req))
                if "Bad%20opening" in url:
                    raise urllib_error.HTTPError(url, 503, "Service Unavailable", {}, None)
                return _FakeHTTPResponse(good_bytes, status=200)

            summary = generate_frames.generate_frames_for_project(
                proj,
                base_backoff_sec=0.0,
                delay_sec=0.0,
                fallback_on_error=True,
                opener=fake_opener,
                sleep_fn=lambda _: None,
            )
            self.assertEqual(summary["downloaded"], 1)
            self.assertEqual(summary["reused_prev_frame"], 0)
            self.assertEqual(summary["fallback_svg"], 1)
            self.assertFalse((proj / "frames" / "scene_01.png").exists())
            self.assertTrue((proj / "frames" / "scene_02.png").exists())
            self.assertEqual(summary["results"][0]["status"], "fallback_svg")

    def test_default_use_pollinations_true_in_shell_and_workflow(self) -> None:
        sh_text = (REPO_ROOT / "scripts" / "cloud_render.sh").read_text(encoding="utf-8")
        wf_text = (REPO_ROOT / ".github" / "workflows" / "cloud_render.yml").read_text(encoding="utf-8")
        self.assertIn("USE_POLLINATIONS=true", sh_text)
        self.assertIn("--no-pollinations)\n      USE_POLLINATIONS=false", sh_text)
        self.assertIn("use_pollinations:", wf_text)
        self.assertIn("default: true", wf_text)
        self.assertIn("steps.target.outputs.use_pollinations != 'false'", wf_text)
        # Quota safety net checks
        self.assertIn("timeout-minutes: 40", wf_text)
        self.assertNotIn("timeout-minutes: 90", wf_text)
        self.assertIn("concurrency:", wf_text)
        self.assertIn("group: cloud-render-${{ inputs.slug || github.event_name }}", wf_text)
        self.assertIn("cancel-in-progress: true", wf_text)
        self.assertIn("--strict --timeout 25 --max-retries 2", wf_text)
        self.assertIn("POLLINATIONS_API_KEY:", wf_text)
        self.assertIn("CLOUDFLARE_ACCOUNT_ID:", wf_text)
        self.assertIn("CLOUDFLARE_API_TOKEN:", wf_text)
        self.assertIn("cron: '0 10 * * *'", wf_text)
        self.assertIn("contents: write", wf_text)
        self.assertIn("thumbnail_builder.py", wf_text)
        self.assertIn("--require-captions", wf_text)
        self.assertEqual(generate_frames.DEFAULT_TIMEOUT_SEC, 25.0)
        self.assertEqual(generate_frames.DEFAULT_MAX_RETRIES, 2)

    def test_auth_providers_and_strict_hard_failsafes(self) -> None:
        import base64
        import os
        from unittest.mock import patch

        # 1. POLLINATIONS_API_KEY routes to gen.pollinations.ai with Bearer header
        with patch.dict(os.environ, {"POLLINATIONS_API_KEY": "sk_test_123"}, clear=True):
            prov = generate_frames.resolve_image_provider("auto")
            self.assertEqual(prov["name"], "pollinations")
            self.assertTrue(prov["authenticated"])
            req, url = generate_frames.build_image_request("stickman", provider=prov, seed=42)
            self.assertTrue(url.startswith("https://gen.pollinations.ai/image/"))
            self.assertEqual(req.get_header("Authorization"), "Bearer sk_test_123")

        # 2. Cloudflare Workers AI uses steps=4 schema, decodes base64, and center-crops square 1024x1024 to 16:9
        cf_env = {"CLOUDFLARE_ACCOUNT_ID": "acct_1", "CLOUDFLARE_API_TOKEN": "tok_1"}
        png_bytes = _make_png_bytes(1280, 720, (250, 246, 238))
        square_bytes = _make_png_bytes(1024, 1024, (255, 255, 255))
        cf_json = json.dumps({"success": True, "result": {"image": base64.b64encode(png_bytes).decode()}}).encode()
        cf_square_json = json.dumps({"success": True, "result": {"image": base64.b64encode(square_bytes).decode()}}).encode()
        with patch.dict(os.environ, cf_env, clear=True):
            prov = generate_frames.resolve_image_provider("auto")
            self.assertEqual(prov["name"], "cloudflare")
            cf_req, _ = generate_frames.build_image_request("stickman", provider=prov, seed=42)
            cf_body = json.loads(cf_req.data.decode("utf-8"))
            self.assertEqual(cf_body, {"prompt": "stickman", "steps": 3})
            decoded = generate_frames._extract_image_bytes(cf_json, "cloudflare")
            self.assertEqual(decoded, png_bytes)
            with tempfile.TemporaryDirectory() as tmp:
                dest = Path(tmp) / "cf_scene.png"
                res = generate_frames.download_frame_with_retry(
                    "https://api.cloudflare.com/test",
                    dest,
                    provider_name="cloudflare",
                    request_obj=cf_req,
                    opener=lambda req, timeout=25.0: _FakeHTTPResponse(cf_square_json, status=200),
                )
                self.assertEqual(res["status"], "downloaded")
                with Image.open(dest) as im:
                    self.assertEqual(im.size, (1280, 720))

        # 3. Strict mode aborts immediately on HTTP 402
        with tempfile.TemporaryDirectory() as tmp:
            proj = Path(tmp) / "strict-402"
            proj.mkdir()
            (proj / "beats.json").write_text(
                json.dumps({"beats": [{"beat_id": 1, "stage": "stage_white_grey", "text": "Beat one."}]}),
                encoding="utf-8",
            )

            def opener_402(req: object, timeout: float = 25.0) -> _FakeHTTPResponse:
                raise urllib_error.HTTPError(getattr(req, "full_url", ""), 402, "Payment Required", {}, None)

            with self.assertRaises(generate_frames.FatalImageProviderError) as ctx:
                generate_frames.generate_frames_for_project(
                    proj, strict=True, base_backoff_sec=0.0, delay_sec=0.0, opener=opener_402, sleep_fn=lambda _: None
                )
            self.assertEqual(ctx.exception.status_code, 402)

        # 4. Strict mode aborts on Frame 0 failure
        with tempfile.TemporaryDirectory() as tmp:
            proj = Path(tmp) / "strict-f0"
            proj.mkdir()
            (proj / "beats.json").write_text(
                json.dumps({"beats": [{"beat_id": 1, "stage": "stage_white_grey", "text": "Frame zero."}]}),
                encoding="utf-8",
            )

            def opener_503(req: object, timeout: float = 25.0) -> _FakeHTTPResponse:
                raise urllib_error.HTTPError(getattr(req, "full_url", ""), 503, "Service Unavailable", {}, None)

            with self.assertRaises(RuntimeError) as ctx:
                generate_frames.generate_frames_for_project(
                    proj, strict=True, base_backoff_sec=0.0, delay_sec=0.0, opener=opener_503, sleep_fn=lambda _: None
                )
            self.assertIn("Frame 0", str(ctx.exception))

        # 5. Strict mode aborts when > 20% of frames fail
        with tempfile.TemporaryDirectory() as tmp:
            proj = Path(tmp) / "strict-pct"
            proj.mkdir()
            beats = [
                {"beat_id": 1, "stage": "stage_white_grey", "text": "Good one."},
                {"beat_id": 2, "stage": "stage_white_grey", "text": "Good two."},
                {"beat_id": 3, "stage": "stage_white_grey", "text": "Good three."},
                {"beat_id": 4, "stage": "stage_white_grey", "text": "Bad four."},
            ]
            (proj / "beats.json").write_text(json.dumps({"beats": beats}), encoding="utf-8")

            def opener_25pct(req: object, timeout: float = 25.0) -> _FakeHTTPResponse:
                url = getattr(req, "full_url", "")
                if "Bad%20four" in url:
                    raise urllib_error.HTTPError(url, 503, "Service Unavailable", {}, None)
                return _FakeHTTPResponse(png_bytes, status=200)

            with self.assertRaises(RuntimeError) as ctx:
                generate_frames.generate_frames_for_project(
                    proj, strict=True, base_backoff_sec=0.0, delay_sec=0.0, opener=opener_25pct, sleep_fn=lambda _: None
                )
            self.assertIn("25.0%", str(ctx.exception))

    def test_generates_from_beats_retries_and_skips_existing_colab_frames(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proj = Path(tmp) / "ep"
            frames_dir = proj / "frames"
            frames_dir.mkdir(parents=True)
            beats = [
                {"beat_id": 1, "stage": "stage_white_grey", "action": "thinking", "prop_type": "clock", "label": "5 PM", "text": "Beat one."},
                {"beat_id": 2, "stage": "stage_space_navy", "action": "shocked", "prop_type": "bed", "label": "2 AM", "text": "Beat two."},
            ]
            (proj / "beats.json").write_text(json.dumps({"beats": beats}), encoding="utf-8")

            # Existing Colab-generated frame must never be overwritten.
            colab_bytes = _make_png_bytes(1280, 720, (12, 34, 56))
            existing = frames_dir / "scene_01.png"
            existing.write_bytes(colab_bytes)

            calls: list[str] = []
            good_bytes = _make_png_bytes(1024, 576, (21, 34, 56))

            def fake_opener(req: object, timeout: float = 60.0) -> _FakeHTTPResponse:
                url = getattr(req, "full_url", str(req))
                calls.append(url)
                if len(calls) == 1:
                    raise urllib_error.HTTPError(url, 429, "Too Many Requests", {}, None)
                return _FakeHTTPResponse(good_bytes, status=200)

            summary = generate_frames.generate_frames_for_project(
                proj,
                seed=777,
                max_retries=3,
                base_backoff_sec=0.01,
                delay_sec=0.0,
                opener=fake_opener,
                sleep_fn=lambda _: None,
            )

            self.assertTrue((proj / "scenes_prompts.json").exists())
            self.assertEqual(summary["skipped"], 1)
            self.assertEqual(summary["downloaded"], 1)
            self.assertEqual(len(calls), 2)
            self.assertIn("seed=777", calls[0])
            # Cohesive full-bleed colored Ink Explainer palette locked (never #152238 dark blue or #FAF6EE/#FFFFFF void)
            self.assertIn("%2389DCFF", calls[0])
            self.assertNotIn("%23152238", calls[0])
            self.assertNotIn("%23FFFFFF", calls[0])
            self.assertNotIn("%23FAF6EE", calls[0])
            self.assertNotIn("visual+concept", calls[0].lower())
            # Colab frame untouched
            self.assertEqual(existing.read_bytes(), colab_bytes)
            # Downloaded frame normalized to 1280x720 PNG
            with Image.open(frames_dir / "scene_02.png") as im:
                self.assertEqual(im.size, (1280, 720))


class HybridRenderTests(unittest.TestCase):
    def test_hybrid_priority_resolution_and_segment_encode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proj = Path(tmp) / "hybrid"
            hooks_dir = proj / "hooks"
            frames_dir = proj / "frames"
            seg_dir = proj / "segments"
            hooks_dir.mkdir(parents=True)
            frames_dir.mkdir(parents=True)
            seg_dir.mkdir(parents=True)

            # Create a tiny 0.2s hook clip (shorter than 0.4s beat to test padding!)
            hook_mp4 = hooks_dir / "hook_01.mp4"
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error",
                    "-f", "lavfi", "-i", "color=c=#152238:s=640x360:r=30:d=0.2",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(hook_mp4),
                ],
                check=True,
            )
            # Also put a lower-priority scene_01.png to prove hook_01.mp4 wins Priority 1.
            (frames_dir / "scene_01.png").write_bytes(_make_png_bytes(1280, 720, (250, 246, 238)))
            (frames_dir / "scene_02.png").write_bytes(_make_png_bytes(1280, 720, (250, 246, 238)))

            beats = [
                {"beat_id": 1, "sentence_id": 1, "start_sec": 0.0, "duration_sec": 0.4, "act": 1, "stage": "stage_space_navy", "label": "HOOK", "text": "Hook clip beat."},
                {"beat_id": 2, "sentence_id": 2, "start_sec": 0.4, "duration_sec": 0.4, "act": 1, "stage": "stage_white_grey", "label": "BIG IDEA", "text": "Frame image beat."},
                {"beat_id": 3, "sentence_id": 3, "start_sec": 0.8, "duration_sec": 0.4, "act": 1, "stage": "stage_white_grey", "label": "FALLBACK", "text": "SVG fallback beat."},
            ]

            enriched = render_video.prepare_assets_and_envelopes(proj, beats)
            self.assertEqual([b["media_mode"] for b in enriched], ["hook_video", "frame_image", "svg_fallback"])
            self.assertEqual(enriched[1]["kb_motion"], "zoom_in")

            # Add extra frames to confirm 4-direction Ken Burns rotation never repeats back-to-back.
            (frames_dir / "scene_04.png").write_bytes(_make_png_bytes(1280, 720, (250, 246, 238)))
            (frames_dir / "scene_05.png").write_bytes(_make_png_bytes(1280, 720, (250, 246, 238)))
            (frames_dir / "scene_06.png").write_bytes(_make_png_bytes(1280, 720, (250, 246, 238)))
            beats_multi = beats + [
                {"beat_id": 4, "sentence_id": 4, "start_sec": 1.2, "duration_sec": 0.4, "act": 1, "stage": "stage_white_grey", "label": "TWO", "text": "Frame four."},
                {"beat_id": 5, "sentence_id": 5, "start_sec": 1.6, "duration_sec": 0.4, "act": 1, "stage": "stage_white_grey", "label": "THREE", "text": "Frame five."},
                {"beat_id": 6, "sentence_id": 6, "start_sec": 2.0, "duration_sec": 0.4, "act": 1, "stage": "stage_white_grey", "label": "FOUR", "text": "Frame six."},
            ]
            enriched_multi = render_video.prepare_assets_and_envelopes(proj, beats_multi)
            kb_modes = [b["kb_motion"] for b in enriched_multi if b["media_mode"] == "frame_image"]
            self.assertEqual(kb_modes, ["zoom_in", "pan_right", "zoom_out", "pan_left"])

            seg_idx, seg_path, seg_dur, n_beats = render_video._render_segment_worker((1, enriched, str(seg_dir), 1))
            self.assertEqual(seg_idx, 1)
            self.assertEqual(n_beats, 3)
            self.assertAlmostEqual(seg_dur, 1.2, delta=0.1)
            self.assertGreater(Path(seg_path).stat().st_size, 5000)

    def test_ken_burns_frame_omits_top_left_keyword_overlay(self) -> None:
        import cairocffi as cairo
        from unittest.mock import patch

        surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, 1920, 1080)
        ctx = cairo.Context(surf)
        img = cairo.ImageSurface(cairo.FORMAT_ARGB32, 1280, 720)
        with patch.object(render_video, "_draw_bold_outlined_callout") as mock_callout:
            render_video._render_ken_burns_frame(
                ctx=ctx,
                img_surf=img,
                beat_id=1,
                f_i=0,
                n_frames=30,
                label_text="SURPRISE AMBUSH",
                dark_bg=False,
                motion_index=0,
            )
            mock_callout.assert_not_called()


if __name__ == "__main__":
    unittest.main()
