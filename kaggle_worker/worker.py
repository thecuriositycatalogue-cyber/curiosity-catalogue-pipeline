#!/usr/bin/env python3
"""100% CPU Ink Explainer render worker for The Curiosity Catalogue.

Synthesizes expressive narration with Chatterbox-Turbo on CPU (supporting
[chuckle], [laugh], [sigh], [cough] emotion tags + optional voice cloning via
assets/voice_ref.wav + FFmpeg broadcast mastering), renders 3-frame hand-drawn
line-boil 2D stickman scenes on CPU from assets/components/ SVGs, mixes SFX,
burns exact-synced ASS captions, and fires finish_upload.yml callback.
"""

from __future__ import annotations

import argparse
import base64
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
from typing import Any
import urllib.request
import wave

DEFAULT_FPS = 30
BOIL_FPS = 6
_PROGRESS_TOPIC: str = ""
_PROGRESS_DRY_RUN: bool = False
_HF_TOKEN: str = ""

EMOTION_TAG_RE = re.compile(
    r"<\s*(?:chuckle|sigh|gasp|laugh|groan|cough)\s*>|\[\s*(?:chuckle|sigh|gasp|laugh|groan|cough)\s*\]",
    flags=re.IGNORECASE,
)


def set_progress_context(*, topic: str | None = None, dry_run: bool = False) -> None:
    global _PROGRESS_TOPIC, _PROGRESS_DRY_RUN
    _PROGRESS_TOPIC = str(topic or "").strip()
    _PROGRESS_DRY_RUN = bool(dry_run)


def _encode_http_header_value(value: str) -> str:
    text = str(value).strip()
    if text.isascii():
        return text
    encoded = base64.b64encode(text.encode("utf-8")).decode("ascii")
    return f"=?UTF-8?B?{encoded}?="


def report_progress(
    msg: str,
    *,
    title: str = "Curiosity CPU Worker",
    topic: str | None = None,
    dry_run: bool | None = None,
    timeout: float = 4,
) -> bool:
    is_dry = _PROGRESS_DRY_RUN if dry_run is None else bool(dry_run)
    resolved_topic = str(
        topic if topic is not None else (os.environ.get("PROGRESS_TOPIC") or os.environ.get("NTFY_TOPIC") or _PROGRESS_TOPIC)
    ).strip()
    if is_dry or not resolved_topic:
        return False
    try:
        req = urllib.request.Request(
            f"https://ntfy.sh/{resolved_topic}",
            data=str(msg).strip().encode("utf-8"),
            method="POST",
            headers={"Title": _encode_http_header_value(title)},
        )
        with urllib.request.urlopen(req, timeout=timeout):
            return True
    except Exception:
        return False


def resolve_hf_token(meta: dict[str, Any] | None = None) -> str:
    for env_name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        val = str(os.environ.get(env_name) or "").strip()
        if val:
            return val
    if meta:
        val = str(meta.get("hf_token") or "").strip()
        if val:
            return val
    if _HF_TOKEN:
        return _HF_TOKEN
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore[import-not-found]
        val = str(UserSecretsClient().get_secret("HF_TOKEN") or "").strip()
        if val:
            return val
    except Exception:
        pass
    return ""


def configure_hf_auth(meta: dict[str, Any] | None = None, *, dry_run: bool = False) -> bool:
    global _HF_TOKEN
    resolved = resolve_hf_token(meta)
    if not resolved:
        return False
    _HF_TOKEN = resolved
    os.environ["HF_TOKEN"] = resolved
    os.environ["HUGGING_FACE_HUB_TOKEN"] = resolved
    if not dry_run:
        try:
            from huggingface_hub import login  # type: ignore[import-not-found]
            login(token=resolved, add_to_git_credential=False)
        except Exception:
            pass
    return True


def strip_emotion_tags(text: str) -> str:
    cleaned = EMOTION_TAG_RE.sub(" ", str(text or ""))
    cleaned = re.sub(r"\s+", " ", cleaned)
    return re.sub(r"\s+([,.!?;:])", r"\1", cleaned).strip()


def _load_render_spec(input_dir: Path | None = None) -> dict[str, Any]:
    candidates = [
        *([] if input_dir is None else [input_dir / "config" / "render_spec.json", input_dir / "render_spec.json"]),
        Path("/kaggle/input/curiosity-job-input/config/render_spec.json"),
        Path("/kaggle/input/curiosity-job-input/render_spec.json"),
        Path(__file__).resolve().parent.parent / "config" / "render_spec.json",
    ]
    for candidate in candidates:
        if candidate.exists():
            try:
                return json.loads(candidate.read_text(encoding="utf-8"))
            except Exception:
                pass
    return {}


RENDER_SPEC = _load_render_spec()
_CAPTION_SPEC = RENDER_SPEC.get("captions") or {}
_AUDIO_SPEC = RENDER_SPEC.get("audio_sync") or {}

SAMPLE_RATE = int(_AUDIO_SPEC.get("sample_rate") or 24000)
CHANNELS = int(_AUDIO_SPEC.get("channels") or 1)
SAMPLE_WIDTH = int(_AUDIO_SPEC.get("sample_width") or 2)


def _find_asset_dir(rel_subpath: str, input_dir: Path | None = None) -> Path | None:
    repo_root = Path(__file__).resolve().parent.parent
    roots = [
        *([] if input_dir is None else [input_dir]),
        Path("/kaggle/input/curiosity-job-input"),
        repo_root,
        Path("."),
    ]
    for root in roots:
        cand = root / rel_subpath
        if cand.exists():
            return cand
    return None


def load_scenes_plan(input_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    for name in ("scenes.json", "scenes_prompts.json"):
        candidate = input_dir / name
        if candidate.exists():
            raw = json.loads(candidate.read_text(encoding="utf-8"))
            scenes = list(raw.get("scenes", raw) if isinstance(raw, dict) else raw)
            script_path = input_dir / "script.json"
            beat_text_by_id: dict[int, str] = {}
            sent_text_by_id: dict[int, str] = {}
            if script_path.exists():
                script_raw = json.loads(script_path.read_text(encoding="utf-8"))
                for s in script_raw.get("sentences") or []:
                    if s.get("sentence_id") is not None:
                        sent_text_by_id[int(s["sentence_id"])] = str(s.get("text") or "").strip()
                for b in script_raw.get("beats") or []:
                    bid = b.get("beat_id")
                    if bid is not None:
                        txt = str(b.get("text") or "").strip()
                        if not txt and b.get("sentence_id") is not None:
                            txt = sent_text_by_id.get(int(b["sentence_id"]), "")
                        beat_text_by_id[int(bid)] = txt
            for sc in scenes:
                if not str(sc.get("narration_text") or sc.get("text") or "").strip():
                    bid = sc.get("beat_id") or sc.get("scene_id")
                    if bid is not None and beat_text_by_id.get(int(bid)):
                        sc["narration_text"] = beat_text_by_id[int(bid)]
            meta = raw if isinstance(raw, dict) else {"scenes": scenes}
            return meta, scenes
    raise FileNotFoundError(f"Neither scenes.json nor scenes_prompts.json found in {input_dir}")


def collect_narration_beats(scenes: list[dict[str, Any]]) -> list[str]:
    lines: list[str] = []
    seen_clean: set[str] = set()
    for sc in scenes:
        raw = str(sc.get("narration_text") or sc.get("text") or "").strip()
        if not raw:
            continue
        key = strip_emotion_tags(raw)
        if key and key in seen_clean:
            continue
        if key:
            seen_clean.add(key)
        lines.append(raw)
    return lines


def ensure_cpu_deps(*, dry_run: bool = False) -> None:
    if dry_run:
        return
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    os.environ.setdefault("HF_HOME", "/tmp/hf_cache")
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", "/tmp/hf_cache/hub")
    Path(os.environ["HUGGINGFACE_HUB_CACHE"]).mkdir(parents=True, exist_ok=True)

    # Install Chatterbox-Turbo deps with --no-deps so Kaggle's torch & transformers stay intact
    pkgs = [
        ("chatterbox", "chatterbox-tts"),
        ("conformer", "conformer"),
        ("s3tokenizer", "s3tokenizer"),
        ("perth", "resemble-perth"),
        ("pyloudnorm", "pyloudnorm"),
        ("omegaconf", "omegaconf"),
        ("antlr4", "antlr4-python3-runtime==4.9.3"),
        ("onnx", "onnx"),
        ("onnxruntime", "onnxruntime"),
    ]
    missing = [pkg for mod, pkg in pkgs if importlib.util.find_spec(mod) is None]
    if missing:
        print(f"Installing CPU packages (--no-deps): {', '.join(missing)}...", flush=True)
        report_progress(f"Startup: installing {len(missing)} CPU packages (--no-deps)", dry_run=dry_run)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--prefer-binary", *missing], check=True)

    if not shutil.which("resvg"):
        try:
            tmp_dir = Path("/tmp/resvg_dl")
            tmp_dir.mkdir(parents=True, exist_ok=True)
            tgz = tmp_dir / "resvg.tar.gz"
            urllib.request.urlretrieve(
                "https://github.com/RazrFalcon/resvg/releases/latest/download/resvg-linux-x86_64.tar.gz",
                str(tgz),
            )
            subprocess.run(["tar", "-xzf", str(tgz), "-C", str(tmp_dir)], check=True)
            bin_src = tmp_dir / "resvg"
            if bin_src.exists():
                bin_dst = Path("/tmp/resvg")
                shutil.copy2(bin_src, bin_dst)
                bin_dst.chmod(0o755)
                os.environ["PATH"] = f"/tmp:{os.environ.get('PATH', '')}"
                print("Installed resvg binary into /tmp/resvg", flush=True)
        except Exception as exc:
            print(f"Note: resvg download skipped ({exc}); trying CairoSVG fallback.", flush=True)
            if importlib.util.find_spec("cairosvg") is None:
                subprocess.run([sys.executable, "-m", "pip", "install", "-q", "cairosvg"], check=True)

def _map_chatterbox_tags(text: str) -> str:
    t = re.sub(r"<\s*chuckle\s*>", "[chuckle]", text, flags=re.IGNORECASE)
    t = re.sub(r"<\s*laugh\s*>", "[laugh]", t, flags=re.IGNORECASE)
    t = re.sub(r"<\s*sigh\s*>", "[sigh]", t, flags=re.IGNORECASE)
    t = re.sub(r"<\s*gasp\s*>", "[sigh]", t, flags=re.IGNORECASE)
    t = re.sub(r"<\s*groan\s*>", "[sigh]", t, flags=re.IGNORECASE)
    t = re.sub(r"<\s*cough\s*>", "[cough]", t, flags=re.IGNORECASE)
    return t.strip()


def synthesize_audio_chatterbox_cpu(
    scenes: list[dict[str, Any]],
    out_wav: Path,
    *,
    input_dir: Path | None = None,
    timings_out: Path | None = None,
    exaggeration: float = 0.65,
    cfg_weight: float = 0.4,
    dry_run: bool = False,
) -> Path:
    narration_lines = collect_narration_beats(scenes)
    if not narration_lines:
        raise ValueError("scenes.json contains no narration_text/text lines for Chatterbox-Turbo.")

    voice_ref = _find_asset_dir("assets/voice_ref.wav", input_dir)
    if dry_run:
        print(
            f"[DRY RUN] Would synthesize {len(narration_lines)} line(s) with Chatterbox-Turbo on CPU "
            f"(voice_ref={voice_ref or 'default'}) -> {out_wav}"
        )
        return out_wav

    import torch
    import torchaudio as ta
    from chatterbox.tts_turbo import ChatterboxTurboTTS  # type: ignore[import-not-found]

    threads = max(1, os.cpu_count() or 4)
    torch.set_num_threads(threads)
    print(f"Loading Chatterbox-Turbo on CPU ({threads} threads, voice_ref={voice_ref or 'default'})...", flush=True)
    report_progress(f"TTS: loading Chatterbox-Turbo on CPU ({len(narration_lines)} lines)", dry_run=dry_run)
    model = ChatterboxTurboTTS.from_pretrained(device="cpu")

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_wav.parent / "_chatterbox_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    pcm_chunks: list[bytes] = []
    line_timings: list[dict[str, Any]] = []
    bytes_per_sec = float(SAMPLE_RATE * SAMPLE_WIDTH * CHANNELS)
    cursor_sec = 0.0

    try:
        for line_idx, raw_line in enumerate(narration_lines, start=1):
            tagged_line = _map_chatterbox_tags(raw_line)
            clean_line = strip_emotion_tags(raw_line) or raw_line
            raw_wav = tmp_dir / f"line_{line_idx:04d}_raw.wav"
            std_wav = tmp_dir / f"line_{line_idx:04d}.wav"

            gen_kwargs: dict[str, Any] = {"exaggeration": exaggeration, "cfg_weight": cfg_weight}
            if voice_ref is not None and voice_ref.is_file():
                gen_kwargs["audio_prompt_path"] = str(voice_ref)
            try:
                wav_tensor = model.generate(tagged_line, **gen_kwargs)
            except TypeError:
                if "audio_prompt_path" in gen_kwargs:
                    try:
                        wav_tensor = model.generate(tagged_line, audio_prompt_path=gen_kwargs["audio_prompt_path"])
                    except TypeError:
                        wav_tensor = model.generate(tagged_line)
                else:
                    wav_tensor = model.generate(tagged_line)
            ta.save(str(raw_wav), wav_tensor, model.sr)

            subprocess.run(
                [
                    "ffmpeg", "-y", "-i", str(raw_wav),
                    "-ar", str(SAMPLE_RATE),
                    "-ac", str(CHANNELS),
                    "-sample_fmt", "s16",
                    str(std_wav),
                ],
                check=True,
                capture_output=True,
            )
            with wave.open(str(std_wav), "rb") as wf:
                frames = wf.readframes(wf.getnframes())
            dur = len(frames) / bytes_per_sec if bytes_per_sec > 0 else 0.0
            line_timings.append(
                {
                    "line_idx": line_idx,
                    "text": raw_line,
                    "clean_text": clean_line,
                    "start_sec": round(cursor_sec, 4),
                    "end_sec": round(cursor_sec + dur, 4),
                    "duration_sec": round(dur, 4),
                    "pcm_bytes": len(frames),
                }
            )
            cursor_sec += dur
            pcm_chunks.append(frames)
            if line_idx % 5 == 0 or line_idx == len(narration_lines):
                print(f"Chatterbox-Turbo CPU: {line_idx}/{len(narration_lines)} lines ({cursor_sec:.1f}s)", flush=True)
                report_progress(f"TTS CPU: {line_idx}/{len(narration_lines)} lines", dry_run=dry_run)

        raw_master = tmp_dir / "master_raw.wav"
        with wave.open(str(raw_master), "wb") as wf:
            wf.setnchannels(CHANNELS)
            wf.setsampwidth(SAMPLE_WIDTH)
            wf.setframerate(SAMPLE_RATE)
            for chunk in pcm_chunks:
                wf.writeframes(chunk)

        # ElevenLabs-style broadcast mastering (highpass + gentle compression + presence EQ + -14 LUFS)
        subprocess.run(
            [
                "ffmpeg", "-y", "-i", str(raw_master),
                "-af", (
                    "highpass=f=80,"
                    "acompressor=threshold=-18dB:ratio=3:attack=5:release=80,"
                    "equalizer=f=3500:t=q:w=1.2:g=2.5,"
                    "loudnorm=I=-14:TP=-1.5:LRA=11"
                ),
                "-ar", str(SAMPLE_RATE),
                "-ac", str(CHANNELS),
                "-sample_fmt", "s16",
                str(out_wav),
            ],
            check=True,
            capture_output=True,
        )

        if timings_out is not None:
            timings_out.parent.mkdir(parents=True, exist_ok=True)
            timings_out.write_text(json.dumps(line_timings, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            print(f"Wrote timings ({len(line_timings)} lines, {cursor_sec:.2f}s) -> {timings_out}", flush=True)
        return out_wav
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        del model
        gc.collect()


def assign_exact_scene_durations(scenes: list[dict[str, Any]], line_timings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not line_timings:
        return scenes
    by_clean: dict[str, list[dict[str, Any]]] = {}
    for sc in scenes:
        key = strip_emotion_tags(str(sc.get("narration_text") or sc.get("text") or ""))
        if key:
            by_clean.setdefault(key, []).append(sc)

    used_ids: set[int] = set()
    for item in line_timings:
        key = str(item.get("clean_text") or strip_emotion_tags(str(item.get("text") or "")))
        matched = [sc for sc in (by_clean.get(key) or []) if id(sc) not in used_ids]
        if not matched:
            continue
        line_start = float(item.get("start_sec") or 0.0)
        line_dur = max(0.4, float(item.get("duration_sec") or 0.4))
        per_scene = line_dur / float(len(matched))
        for i, sc in enumerate(matched):
            used_ids.add(id(sc))
            sc["start_sec"] = round(line_start + i * per_scene, 3)
            sc["duration_sec"] = round(per_scene, 3)

    if len(used_ids) < len(scenes):
        total_audio_s = max(0.4, float(line_timings[-1].get("end_sec") or 0.0))
        unused = [sc for sc in scenes if id(sc) not in used_ids]
        assigned_ends = [
            float(sc.get("start_sec") or 0.0) + float(sc.get("duration_sec") or 0.0)
            for sc in scenes
            if id(sc) in used_ids
        ]
        cursor_fb = max([0.0, *assigned_ends])
        rem_s = max(0.4 * len(unused), total_audio_s - cursor_fb)
        step_s = max(0.4, rem_s / float(len(unused)))
        for sc in scenes:
            if id(sc) not in used_ids:
                sc["start_sec"] = round(cursor_fb, 3)
                sc["duration_sec"] = round(step_s, 3)
                cursor_fb += step_s
    return scenes


def _pick_pose_and_stage(scene: dict[str, Any], idx: int, available_poses: list[str], available_stages: list[str]) -> tuple[str, str, str]:
    blob = f"{scene.get('prompt', '')} {scene.get('narration_text', '')} {scene.get('text', '')}".lower()

    pose = str(scene.get("pose") or "").strip().lower()
    if pose not in available_poses:
        if any(w in blob for w in ("shock", "cringe", "embarrass", "horror", "sudden", "gasp", "panic")):
            pose = "shocked"
        elif any(w in blob for w in ("stress", "anxiet", "overwhelm", "worry", "tired", "freeze", "exhaust")):
            pose = "stressed"
        elif any(w in blob for w in ("celebrat", "happy", "win", "relief", "laugh", "joy", "proud")):
            pose = "celebrating"
        elif any(w in blob for w in ("point", "show", "look", "notice", "explain", "fact", "study")):
            pose = "pointing"
        elif any(w in blob for w in ("think", "brain", "memory", "remember", "wonder", "question", "why")):
            pose = "thinking"
        elif any(w in blob for w in ("curious", "interesting", "secret", "discover", "weird")):
            pose = "curious"
        else:
            pose = "neutral"
        if pose not in available_poses and available_poses:
            pose = available_poses[idx % len(available_poses)]

    stage = str(scene.get("stage") or "").strip().lower()
    if stage not in available_stages:
        if any(w in blob for w in ("night", "2 am", "3 am", "sleep", "dark", "space", "bed", "midnight")):
            stage = "stage_space_navy"
        elif any(w in blob for w in ("outside", "sky", "day", "walk", "sun", "morning")):
            stage = "stage_sky"
        elif available_stages:
            light = [s for s in available_stages if "white" in s] or available_stages
            stage = light[idx % len(light)]

    callout = str(scene.get("callout") or "").strip().lower()
    if not callout:
        if any(w in blob for w in ("wrong", "mistake", "never", "fail", "bad", "stop")):
            callout = "badge_cross"
        elif any(w in blob for w in ("right", "truth", "actually", "fix", "works", "correct")):
            callout = "badge_check"
        elif any(w in blob for w in ("point", "key", "important", "reason", "here")):
            callout = "red_arrow"
    return pose, stage, callout


def _extract_svg_inner(svg_path: Path) -> str:
    txt = svg_path.read_text(encoding="utf-8", errors="ignore")
    m = re.search(r"<svg[^>]*>(.*)</svg>", txt, flags=re.DOTALL | re.IGNORECASE)
    return m.group(1).strip() if m else txt


def _build_ink_explainer_svg(
    *,
    stage_svg: Path | None,
    pose_svg: Path | None,
    callout_svg: Path | None,
    prop_svg: str,
    seed: int,
    frame_idx: int,
    flip_x: bool = False,
) -> str:
    rng = random.Random(seed * 31 + frame_idx * 17)
    dx = rng.uniform(-2.2, 2.2)
    dy = rng.uniform(-2.2, 2.2)
    rot = rng.uniform(-0.6, 0.6)
    cdx = rng.uniform(-2.5, 2.5)
    cdy = rng.uniform(-2.5, 2.5)

    stage_inner = _extract_svg_inner(stage_svg) if stage_svg and stage_svg.exists() else '<rect width="1920" height="1080" fill="#FBF8F1"/>'
    pose_inner = _extract_svg_inner(pose_svg) if pose_svg and pose_svg.exists() else (
        '<circle cx="960" cy="360" r="95" fill="#FFFFFF" stroke="#111111" stroke-width="10"/>'
        '<circle cx="930" cy="345" r="9" fill="#111111"/><circle cx="990" cy="345" r="9" fill="#111111"/>'
        '<path d="M 935 395 Q 960 415 985 395" fill="none" stroke="#111111" stroke-width="8" stroke-linecap="round"/>'
        '<line x1="960" y1="455" x2="960" y2="740" stroke="#111111" stroke-width="10" stroke-linecap="round"/>'
        '<line x1="960" y1="530" x2="850" y2="630" stroke="#111111" stroke-width="10" stroke-linecap="round"/>'
        '<line x1="960" y1="530" x2="1070" y2="630" stroke="#111111" stroke-width="10" stroke-linecap="round"/>'
        '<line x1="960" y1="740" x2="880" y2="910" stroke="#111111" stroke-width="10" stroke-linecap="round"/>'
        '<line x1="960" y1="740" x2="1040" y2="910" stroke="#111111" stroke-width="10" stroke-linecap="round"/>'
    )
    callout_inner = _extract_svg_inner(callout_svg) if callout_svg and callout_svg.exists() else ""

    flip_tf = "translate(1920,0) scale(-1,1)" if flip_x else ""
    boil_tf = f"translate({dx:.2f},{dy:.2f}) rotate({rot:.2f} 960 540) {flip_tf}".strip()

    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1920" height="1080" viewBox="0 0 1920 1080">',
        f'  <g id="stage">{stage_inner}</g>',
        f'  <g id="character" transform="{boil_tf}">{pose_inner}</g>',
    ]
    if prop_svg.strip():
        parts.append(f'  <g id="prop" transform="translate({cdx:.2f},{cdy:.2f})">{prop_svg}</g>')
    if callout_inner:
        parts.append(f'  <g id="callout" transform="translate({cdx:.2f},{cdy:.2f})">{callout_inner}</g>')
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def _rasterize_svg_to_png(svg_path: Path, png_path: Path) -> None:
    if shutil.which("resvg"):
        subprocess.run(["resvg", str(svg_path), str(png_path), "--width", "1920", "--height", "1080"], check=True, capture_output=True)
        return
    import cairosvg  # type: ignore[import-not-found]
    cairosvg.svg2png(url=str(svg_path), write_to=str(png_path), output_width=1920, output_height=1080)


def _stamp_overlay_text(image_path: Path, overlay_text: str) -> None:
    text = str(overlay_text or "").strip()
    if not text or not image_path.exists():
        return
    try:
        from PIL import Image, ImageDraw, ImageFont
        with Image.open(image_path) as im:
            canvas = im.convert("RGBA")
        draw = ImageDraw.Draw(canvas)
        font_candidates = (
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        )
        font_path = next((p for p in font_candidates if Path(p).exists()), None)
        font = ImageFont.truetype(font_path, 48) if font_path else ImageFont.load_default()
        pos = (48, 36)
        draw.text((pos[0] + 3, pos[1] + 3), text, font=font, fill=(0, 0, 0, 200), stroke_width=5, stroke_fill=(0, 0, 0, 200))
        draw.text(pos, text, font=font, fill=(255, 240, 140, 255), stroke_width=4, stroke_fill=(0, 0, 0, 255))
        canvas.convert("RGB").save(image_path, format="PNG")
    except Exception as exc:
        print(f"Warning: overlay_text stamp skipped ({exc})", file=sys.stderr)


def render_cpu_scene_segments(
    scenes: list[dict[str, Any]],
    frames_dir: Path,
    segs_dir: Path,
    *,
    input_dir: Path | None = None,
    dry_run: bool = False,
) -> list[Path]:
    frames_dir.mkdir(parents=True, exist_ok=True)
    segs_dir.mkdir(parents=True, exist_ok=True)

    comp_dir = _find_asset_dir("assets/components", input_dir)
    poses_map: dict[str, Path] = {}
    stages_map: dict[str, Path] = {}
    callouts_map: dict[str, Path] = {}
    if comp_dir and comp_dir.is_dir():
        for p in (comp_dir / "poses").glob("*.svg") if (comp_dir / "poses").is_dir() else []:
            poses_map[p.stem.lower()] = p
        for p in (comp_dir / "stages").glob("*.svg") if (comp_dir / "stages").is_dir() else []:
            stages_map[p.stem.lower()] = p
        for p in (comp_dir / "callouts").glob("*.svg") if (comp_dir / "callouts").is_dir() else []:
            callouts_map[p.stem.lower()] = p

    print(
        f"CPU Ink Explainer renderer: {len(poses_map)} poses, {len(stages_map)} stages, {len(callouts_map)} callouts",
        flush=True,
    )

    seg_paths: list[Path] = []
    for idx, sc in enumerate(scenes, start=1):
        sid = int(sc.get("scene_id") or sc.get("beat_id") or idx)
        dur = max(0.4, float(sc.get("duration_sec") or 3.0))
        out_seg = segs_dir / f"seg_{sid:03d}.mp4"
        if dry_run:
            seg_paths.append(out_seg)
            continue

        pose_name, stage_name, callout_name = _pick_pose_and_stage(
            sc, idx - 1, sorted(poses_map.keys()), sorted(stages_map.keys())
        )
        prop_svg = str(sc.get("prop_svg") or "")
        overlay_text = str(sc.get("overlay_text") or "").strip()
        flip_x = bool(sc.get("flip_x", idx % 2 == 0))
        seed = int(hashlib.md5(f"{sid}:{pose_name}:{stage_name}".encode()).hexdigest()[:8], 16)

        boil_pngs: list[Path] = []
        for f_i in (1, 2, 3):
            svg_file = frames_dir / f"scene_{sid:03d}_f{f_i}.svg"
            png_file = frames_dir / f"scene_{sid:03d}_f{f_i}.png"
            svg_txt = _build_ink_explainer_svg(
                stage_svg=stages_map.get(stage_name),
                pose_svg=poses_map.get(pose_name),
                callout_svg=callouts_map.get(callout_name),
                prop_svg=prop_svg,
                seed=seed,
                frame_idx=f_i,
                flip_x=flip_x,
            )
            svg_file.write_text(svg_txt, encoding="utf-8")
            _rasterize_svg_to_png(svg_file, png_file)
            if overlay_text:
                _stamp_overlay_text(png_file, overlay_text)
            boil_pngs.append(png_file)

        boil_list = frames_dir / f"boil_{sid:03d}.txt"
        step = 1.0 / float(BOIL_FPS)
        lines: list[str] = []
        t = 0.0
        k = 0
        while t < dur + step:
            lines.append(f"file '{boil_pngs[k % 3].resolve()}'")
            lines.append(f"duration {step:.4f}")
            t += step
            k += 1
        lines.append(f"file '{boil_pngs[(k - 1) % 3].resolve()}'")
        boil_list.write_text("\n".join(lines) + "\n", encoding="utf-8")

        subprocess.run(
            [
                "ffmpeg", "-y",
                "-f", "concat", "-safe", "0", "-i", str(boil_list),
                "-t", f"{dur:.3f}",
                "-vf", f"fps={DEFAULT_FPS},format=yuv420p",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
                "-an",
                str(out_seg),
            ],
            check=True,
            capture_output=True,
        )
        seg_paths.append(out_seg)
        if idx % 10 == 0 or idx == len(scenes):
            print(f"Rendered CPU SVG segment {idx}/{len(scenes)} ({pose_name} @ {stage_name})", flush=True)
            report_progress(f"Visuals CPU: {idx}/{len(scenes)} scenes", dry_run=dry_run)

    return seg_paths


def _format_ass_timestamp(seconds: float) -> str:
    clamped = max(0.0, float(seconds))
    total_cs = int(round(clamped * 100.0))
    hours, rem = divmod(total_cs, 360000)
    minutes, rem = divmod(rem, 6000)
    secs, cs = divmod(rem, 100)
    return f"{hours}:{minutes:02d}:{secs:02d}.{cs:02d}"


def _escape_ffmpeg_filter_path(path: Path) -> str:
    posix = path.resolve().as_posix()
    for ch in ("\\", ":", "'", "[", "]", ",", ";"):
        posix = posix.replace(ch, f"\\{ch}")
    return posix


def _chunk_caption_words(text: str, *, max_words: int = 5) -> list[str]:
    clean = strip_emotion_tags(text)
    words = clean.split()
    if not words:
        return []
    cap = max(3, min(5, int(max_words)))
    chunks: list[str] = []
    cur: list[str] = []
    for w in words:
        cur.append(w)
        if len(cur) >= cap or (len(cur) >= 3 and w.endswith((".", "!", "?", "—", ";"))):
            chunks.append(" ".join(cur))
            cur = []
    if cur:
        if len(cur) == 1 and chunks and len(chunks[-1].split()) < cap:
            chunks[-1] = f"{chunks[-1]} {cur[0]}"
        else:
            chunks.append(" ".join(cur))
    return chunks


def write_ass_captions(line_timings: list[dict[str, Any]], out_ass: Path) -> Path:
    font_name = str(_CAPTION_SPEC.get("font_name") or "DejaVu Sans")
    font_size = int(_CAPTION_SPEC.get("font_size") or 62)
    outline = int(_CAPTION_SPEC.get("outline") or 5)
    shadow = int(_CAPTION_SPEC.get("shadow") or 2)
    margin_v = int(_CAPTION_SPEC.get("margin_v") or 72)
    margin_l = int(_CAPTION_SPEC.get("margin_l") or 90)
    margin_r = int(_CAPTION_SPEC.get("margin_r") or 90)
    alignment = int(_CAPTION_SPEC.get("alignment") or 2)
    max_words = int(_CAPTION_SPEC.get("max_words_per_chunk") or 5)
    uppercase = bool(_CAPTION_SPEC.get("uppercase", False))

    header = (
        "[Script Info]\nScriptType: v4.00+\nPlayResX: 1920\nPlayResY: 1080\nWrapStyle: 0\nScaledBorderAndShadow: yes\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, "
        "Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Default,{font_name},{font_size},&H00FFFFFF,&H00FFFFFF,&H00000000,&H99000000,"
        f"-1,0,0,0,100,100,0,0,1,{outline},{shadow},{alignment},{margin_l},{margin_r},{margin_v},1\n\n"
        "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )
    events: list[str] = []
    for item in line_timings:
        start_s = float(item.get("start_sec") or 0.0)
        end_s = max(start_s + 0.1, float(item.get("end_sec") or (start_s + 1.0)))
        chunks = _chunk_caption_words(str(item.get("text") or ""), max_words=max_words)
        if not chunks:
            continue
        weights = [max(1, len(c.replace(" ", ""))) for c in chunks]
        total_w = float(sum(weights))
        span = end_s - start_s
        cursor = start_s
        for ch, w in zip(chunks, weights):
            dur = span * (w / total_w)
            seg_end = min(end_s, cursor + dur)
            safe_txt = (ch.upper() if uppercase else ch).replace("\\", r"\\").replace("{", r"\{").replace("}", r"\}")
            events.append(f"Dialogue: 0,{_format_ass_timestamp(cursor)},{_format_ass_timestamp(seg_end)},Default,,0,0,0,,{safe_txt}")
            cursor = seg_end

    out_ass.parent.mkdir(parents=True, exist_ok=True)
    out_ass.write_text(header + "\n".join(events) + ("\n" if events else ""), encoding="utf-8")
    print(f"Wrote synced ASS captions ({len(events)} chunks) -> {out_ass}", flush=True)
    return out_ass


def assemble_final_1080p(
    segment_paths: list[Path],
    audio_path: Path | None,
    final_mp4: Path,
    *,
    captions_ass: Path | None = None,
    input_dir: Path | None = None,
    dry_run: bool = False,
) -> Path:
    if dry_run:
        print(f"[DRY RUN] Would assemble {len(segment_paths)} segments + {audio_path} -> {final_mp4}")
        return final_mp4

    final_audio = audio_path
    ambient_bed = _find_asset_dir("assets/sfx/ambient_bed.wav", input_dir)
    if audio_path and audio_path.exists() and ambient_bed and ambient_bed.is_file():
        mixed_wav = final_mp4.parent / "master_mixed.wav"
        try:
            subprocess.run(
                [
                    "ffmpeg", "-y",
                    "-i", str(audio_path),
                    "-stream_loop", "-1", "-i", str(ambient_bed),
                    "-filter_complex", "[1:a]volume=-26dB[bed];[0:a][bed]amix=inputs=2:duration=first:dropout_transition=2[out]",
                    "-map", "[out]", "-ar", str(SAMPLE_RATE), "-ac", "2",
                    str(mixed_wav),
                ],
                check=True,
                capture_output=True,
            )
            final_audio = mixed_wav
        except Exception:
            final_audio = audio_path

    concat_list = final_mp4.parent / "concat_list.txt"
    concat_list.write_text("\n".join(f"file '{p.resolve()}'" for p in segment_paths) + "\n", encoding="utf-8")
    cmd = ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_list)]
    if final_audio and final_audio.exists():
        cmd.extend(["-i", str(final_audio)])
    if captions_ass and captions_ass.exists() and "Dialogue:" in captions_ass.read_text(encoding="utf-8", errors="ignore"):
        escaped = _escape_ffmpeg_filter_path(captions_ass)
        cmd.extend(["-vf", f"ass={escaped}", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p"])
    else:
        cmd.extend(["-c:v", "copy"])
    if final_audio and final_audio.exists():
        cmd.extend(["-c:a", "aac", "-b:a", "192k", "-shortest"])
    cmd.extend(["-movflags", "+faststart", str(final_mp4)])
    try:
        subprocess.run(cmd, check=True)
        return final_mp4
    finally:
        concat_list.unlink(missing_ok=True)


def resolve_gh_dispatch_token() -> str:
    val = str(os.environ.get("GH_DISPATCH_TOKEN") or "").strip()
    if val:
        return val
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore[import-not-found]
        return str(UserSecretsClient().get_secret("GH_DISPATCH_TOKEN") or "").strip()
    except Exception:
        return ""


def send_gh_dispatch_callback(
    *,
    status: str,
    slug: str,
    schedule: str,
    max_scenes: str,
    source_run_id: str,
    gh_repo: str,
    error_msg: str = "",
    dry_run: bool = False,
) -> bool:
    if dry_run or os.environ.get("SKIP_GH_CALLBACK") == "1":
        return False
    repo = str(gh_repo or os.environ.get("GH_REPO") or "thecuriositycatalogue-cyber/curiosity-catalogue-pipeline").strip()
    token = resolve_gh_dispatch_token()
    if not token:
        print("Warning: GH_DISPATCH_TOKEN not set; skipping GitHub callback.", file=sys.stderr, flush=True)
        return False
    payload = {
        "event_type": "kaggle_render_complete",
        "client_payload": {
            "status": "success" if status == "success" else "failed",
            "slug": str(slug or "").strip(),
            "schedule": str(schedule or "false").strip().lower(),
            "max_scenes": str(max_scenes or "").strip(),
            "source_run_id": str(source_run_id or "").strip(),
            "kernel_ref": "shivendradudhepatil/curiosity-render-worker",
            "error": str(error_msg or "")[:300],
        },
    }
    try:
        req = urllib.request.Request(
            f"https://api.github.com/repos/{repo}/dispatches",
            data=json.dumps(payload).encode("utf-8"),
            method="POST",
            headers={
                "Accept": "application/vnd.github+json",
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
                "User-Agent": "curiosity-cpu-worker/2.0",
                "X-GitHub-Api-Version": "2022-11-28",
            },
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            print(f"Sent repository_dispatch callback (status={status}, http={getattr(resp, 'status', 204)}).", flush=True)
            return True
    except Exception as exc:
        print(f"Warning: repository_dispatch callback failed ({exc})", file=sys.stderr, flush=True)
        return False


def main() -> int:
    parser = argparse.ArgumentParser(description="100% CPU Ink Explainer render worker for The Curiosity Catalogue.")
    parser.add_argument("--input-dir", type=Path, default=Path("/kaggle/input/curiosity-job-input"))
    parser.add_argument("--output-dir", type=Path, default=Path("/kaggle/working/output"))
    parser.add_argument("--dry-run", action="store_true", help="Validate plan without running TTS or FFmpeg")
    args = parser.parse_args()

    meta, scenes = load_scenes_plan(args.input_dir)
    set_progress_context(topic=str(meta.get("progress_topic") or ""), dry_run=args.dry_run)
    job_slug = str(meta.get("slug") or os.environ.get("JOB_SLUG") or "").strip()
    job_schedule = str(meta.get("schedule") if meta.get("schedule") is not None else "true").strip().lower()
    raw_max = str(meta.get("max_scenes") if meta.get("max_scenes") is not None else (os.environ.get("MAX_SCENES") or "")).strip()
    job_max_scenes = raw_max if raw_max.isdigit() and int(raw_max) > 0 else ""
    if job_max_scenes:
        cap = int(job_max_scenes)
        scenes = scenes[:cap]
    job_source_run_id = str(meta.get("source_run_id") or "").strip()
    job_gh_repo = str(meta.get("gh_repo") or os.environ.get("GH_REPO") or "thecuriositycatalogue-cyber/curiosity-catalogue-pipeline").strip()

    configure_hf_auth(meta=meta, dry_run=args.dry_run)
    report_progress(f"CPU Worker started for {job_slug or 'unknown'} ({len(scenes)} scenes)", dry_run=args.dry_run)

    callback_status = "failed"
    callback_error = ""
    try:
        frames_dir = args.output_dir / "frames"
        segs_dir = args.output_dir / "segments"
        args.output_dir.mkdir(parents=True, exist_ok=True)
        segs_dir.mkdir(parents=True, exist_ok=True)

        ensure_cpu_deps(dry_run=args.dry_run)
        timings_path = args.output_dir / "orpheus_line_timings.json"
        captions_ass_path = args.output_dir / "captions.ass"
        audio_path = synthesize_audio_chatterbox_cpu(
            scenes,
            args.output_dir / "master_audio_orpheus.wav",
            input_dir=args.input_dir,
            timings_out=timings_path,
            dry_run=args.dry_run,
        )

        if not args.dry_run and timings_path.exists():
            line_timings = json.loads(timings_path.read_text(encoding="utf-8"))
            assign_exact_scene_durations(scenes, line_timings)
            write_ass_captions(line_timings, captions_ass_path)

        seg_paths = render_cpu_scene_segments(
            scenes,
            frames_dir,
            segs_dir,
            input_dir=args.input_dir,
            dry_run=args.dry_run,
        )

        final_mp4 = assemble_final_1080p(
            seg_paths,
            audio_path,
            args.output_dir / "final_1080p.mp4",
            captions_ass=captions_ass_path if captions_ass_path.exists() else None,
            input_dir=args.input_dir,
            dry_run=args.dry_run,
        )
        report_progress(f"Finish: {final_mp4.name} ready ({len(scenes)} CPU Ink Explainer scenes)", dry_run=args.dry_run)
        callback_status = "success"
        return 0
    except Exception as exc:
        callback_status = "failed"
        callback_error = f"{type(exc).__name__}: {str(exc)[:240]}"
        report_progress(f"ERROR: {callback_error[:200]}", dry_run=args.dry_run)
        raise
    finally:
        send_gh_dispatch_callback(
            status=callback_status,
            slug=job_slug,
            schedule=job_schedule,
            max_scenes=job_max_scenes,
            source_run_id=job_source_run_id,
            gh_repo=job_gh_repo,
            error_msg=callback_error,
            dry_run=args.dry_run,
        )


if __name__ == "__main__":
    raise SystemExit(main())
