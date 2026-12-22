#!/usr/bin/env python3
"""Kaggle T4 x2 hybrid render worker for The Curiosity Catalogue.

Reads `scenes.json` (or `scenes_prompts.json`), generates ALL static frames with
SDXL-Turbo / SDXL-Lightning on GPU, generates AI video clips ONLY for scenes where
`"animate": true` (respecting `max_animated = min(15, max(1, int(est_minutes)))`),
and prepares the crisp 1080p MP4 render (Lanczos + unsharp + CRF 18, Kokoro af_heart).

Run with `--dry-run` locally to validate a `scenes.json` plan without GPU weights.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

DEFAULT_IMAGE_MODEL = os.environ.get("SDXL_MODEL_ID", "stabilityai/sdxl-turbo")
DEFAULT_VIDEO_MODEL = os.environ.get("VIDEO_MODEL_ID", "Wan-AI/Wan2.1-I2V-14B-480P")
DEFAULT_ORPHEUS_MODEL = os.environ.get("ORPHEUS_MODEL_ID", "canopylabs/orpheus-3b-0.1-ft")
DEFAULT_ORPHEUS_QUANT_MODEL = os.environ.get("ORPHEUS_QUANT_MODEL_ID", "unsloth/orpheus-3b-0.1-ft-unsloth-bnb-4bit")
DEFAULT_ORPHEUS_VOICE = "tara"
DEFAULT_ORPHEUS_REPETITION_PENALTY = 1.1
DEFAULT_TTS_VOICE = "af_heart"
DEFAULT_FPS = 30
MAX_ANIMATED_HARD_CAP = 15

ORPHEUS_EMOTION_TAG_PATTERN = re.compile(
    r"<\s*(?:chuckle|sigh|gasp|laugh|groan)\s*>",
    flags=re.IGNORECASE,
)


def strip_emotion_tags(text: str) -> str:
    """Remove inline Orpheus emotion tags (<chuckle>, <sigh>, <gasp>, <laugh>, <groan>) cleanly."""
    cleaned = ORPHEUS_EMOTION_TAG_PATTERN.sub(" ", str(text or ""))
    cleaned = re.sub(r"\s+", " ", cleaned)
    return re.sub(r"\s+([,.!?;:])", r"\1", cleaned).strip()

FFMPEG_CRISP_VF = (
    "scale=1920:1080:force_original_aspect_ratio=increase:flags=lanczos,"
    "crop=1920:1080,"
    "unsharp=5:5:0.7:3:3:0.0"
)


def compute_max_animated(estimated_duration_minutes: float) -> int:
    return min(MAX_ANIMATED_HARD_CAP, max(1, int(estimated_duration_minutes)))


def load_scenes_plan(input_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    for name in ("scenes.json", "scenes_prompts.json"):
        candidate = input_dir / name
        if candidate.exists():
            raw = json.loads(candidate.read_text(encoding="utf-8"))
            scenes = list(raw.get("scenes", raw) if isinstance(raw, dict) else raw)
            for sc in scenes:
                sc["animate"] = bool(sc.get("animate", False))
            meta = raw if isinstance(raw, dict) else {"scenes": scenes}
            return meta, scenes
    raise FileNotFoundError(f"Neither scenes.json nor scenes_prompts.json found in {input_dir}")


def generate_static_frames(
    scenes: list[dict[str, Any]],
    style_lock: str,
    frames_dir: Path,
    *,
    model_id: str = DEFAULT_IMAGE_MODEL,
    width: int = 1024,
    height: int = 576,
    steps: int = 4,
    dry_run: bool = False,
) -> list[Path]:
    """Generate static 16:9 PNG frames for ALL scenes on Kaggle T4 GPU using SDXL-Turbo / SDXL-Lightning."""
    frames_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []

    if dry_run:
        for idx, sc in enumerate(scenes, start=1):
            filename = str(sc.get("filename") or f"scene_{idx:02d}.png")
            outputs.append(frames_dir / filename)
        print(f"[DRY RUN] Would generate {len(outputs)} static frames using {model_id} ({width}x{height}, steps={steps}).")
        return outputs

    import torch
    from diffusers import AutoPipelineForText2Image

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    pipe = AutoPipelineForText2Image.from_pretrained(model_id, torch_dtype=dtype, variant="fp16" if device == "cuda" else None)
    pipe = pipe.to(device)
    if device == "cuda":
        pipe.enable_attention_slicing()

    seed = int(os.environ.get("RENDER_SEED", "42"))
    for idx, sc in enumerate(scenes, start=1):
        filename = str(sc.get("filename") or f"scene_{idx:02d}.png")
        dest = frames_dir / filename
        if dest.exists() and dest.stat().st_size > 0:
            outputs.append(dest)
            continue
        prompt = f"{style_lock}, {sc.get('prompt', '')}".strip(", ")
        gen = torch.Generator(device=device).manual_seed(seed + idx)
        image = pipe(
            prompt=prompt,
            width=width,
            height=height,
            num_inference_steps=steps,
            guidance_scale=0.0 if "turbo" in model_id.lower() else 1.5,
            generator=gen,
        ).images[0]
        image.save(dest, format="PNG")
        outputs.append(dest)
        print(f"Generated static frame {dest.name} ({width}x{height})")

    return outputs


def generate_animated_clips(
    scenes: list[dict[str, Any]],
    frames_dir: Path,
    clips_dir: Path,
    *,
    video_model_id: str = DEFAULT_VIDEO_MODEL,
    dry_run: bool = False,
) -> list[Path]:
    """Generate AI video clips ONLY for scenes where `"animate": true`."""
    animated = [sc for sc in scenes if sc.get("animate")]
    clips_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []

    if dry_run:
        for sc in animated:
            sid = int(sc.get("scene_id") or sc.get("beat_id") or 0)
            outputs.append(clips_dir / f"clip_{sid:02d}.mp4")
        print(
            f"[DRY RUN] Would generate {len(outputs)} AI video clip(s) using {video_model_id} "
            f"(skipping {len(scenes) - len(outputs)} static scenes)."
        )
        return outputs

    if not animated:
        print("No scenes marked animate=true; skipping AI video generation.")
        return outputs

    for sc in animated:
        sid = int(sc.get("scene_id") or sc.get("beat_id") or 0)
        frame_path = frames_dir / str(sc.get("filename") or f"scene_{sid:02d}.png")
        clip_path = clips_dir / f"clip_{sid:02d}.mp4"
        if clip_path.exists() and clip_path.stat().st_size > 0:
            outputs.append(clip_path)
            continue
        # Hook for Kaggle T4 x2 I2V backend (e.g. CogVideoX-2b / SVD / Wan2.1-I2V).
        # Replace this placeholder call with the loaded diffusers I2V pipeline on Kaggle.
        raise NotImplementedError(
            f"Plug in I2V pipeline '{video_model_id}' for {frame_path.name} -> {clip_path.name} "
            "before executing non-dry-run animated clip generation on Kaggle GPU."
        )
    return outputs


def build_scene_ffmpeg_cmd(
    *,
    scene: dict[str, Any],
    frame_path: Path,
    clip_path: Path | None,
    duration_sec: float,
    out_seg: Path,
    fps: int = DEFAULT_FPS,
) -> list[str]:
    """Build crisp 1080p Lanczos + unsharp + CRF 18 FFmpeg command for a static or animated scene."""
    if scene.get("animate") and clip_path is not None and clip_path.exists():
        return [
            "ffmpeg", "-y", "-i", str(clip_path),
            "-vf", f"{FFMPEG_CRISP_VF},fps={fps}",
            "-t", f"{duration_sec:.3f}",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
            str(out_seg),
        ]

    # Static scene: subtle smooth Ken Burns zoom-in with crisp 1920x1080 Lanczos + unsharp
    n_frames = max(1, int(round(duration_sec * fps)))
    vf = (
        f"scale=1920:1080:force_original_aspect_ratio=increase:flags=lanczos,"
        f"crop=1920:1080,"
        f"zoompan=z='min(zoom+0.0008,1.08)':d={n_frames}:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s=1920x1080:fps={fps},"
        f"unsharp=5:5:0.7:3:3:0.0"
    )
    return [
        "ffmpeg", "-y", "-loop", "1", "-i", str(frame_path),
        "-vf", vf,
        "-t", f"{duration_sec:.3f}",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
        str(out_seg),
    ]


def collect_narration_beats(scenes: list[dict[str, Any]]) -> list[str]:
    """Extract ordered unique narration lines preserving inline Orpheus emotion tags."""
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


def synthesize_audio_orpheus(
    scenes: list[dict[str, Any]],
    out_wav: Path,
    *,
    model_id: str = DEFAULT_ORPHEUS_MODEL,
    quant_model_id: str = DEFAULT_ORPHEUS_QUANT_MODEL,
    voice: str = DEFAULT_ORPHEUS_VOICE,
    repetition_penalty: float = DEFAULT_ORPHEUS_REPETITION_PENALTY,
    fallback_wav: Path | None = None,
    dry_run: bool = False,
) -> tuple[Path | None, str]:
    """Synthesize master_audio.wav with Orpheus TTS on Kaggle T4 GPU; fall back to Kokoro af_heart."""
    narration_lines = collect_narration_beats(scenes)
    if not narration_lines:
        if fallback_wav and fallback_wav.exists():
            print("No narration_text in scenes.json; using pre-synthesized Kokoro af_heart master_audio.wav.")
            return fallback_wav, "kokoro_fallback"
        return None, "none"

    if dry_run:
        print(
            f"[DRY RUN] Would synthesize {len(narration_lines)} tagged narration line(s) via Orpheus TTS "
            f"(model={model_id}, quant_fallback={quant_model_id}, voice={voice}, repetition_penalty={repetition_penalty})."
        )
        return out_wav, "orpheus_dry_run"

    # Keep fallback automatic if Orpheus dependencies or GPU are unavailable.
    try:
        from orpheus_tts import OrpheusModel  # type: ignore[import-not-found]
        import wave

        active_model = model_id
        try:
            engine = OrpheusModel(model_name=active_model)
        except Exception as load_exc:
            print(f"Warning: Orpheus '{active_model}' failed ({load_exc}); trying quantized fallback '{quant_model_id}'...")
            active_model = quant_model_id
            engine = OrpheusModel(model_name=active_model)

        out_wav.parent.mkdir(parents=True, exist_ok=True)
        pcm_chunks: list[bytes] = []
        for line in narration_lines:
            syn_tokens = engine.generate_speech(
                prompt=line,
                voice=voice,
                repetition_penalty=repetition_penalty,
            )
            for chunk in syn_tokens:
                pcm_chunks.append(chunk)

        with wave.open(str(out_wav), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(24000)
            for chunk in pcm_chunks:
                wf.writeframes(chunk)

        print(f"Synthesized Orpheus TTS ({active_model}, voice={voice}, repetition_penalty={repetition_penalty}) -> {out_wav}")
        return out_wav, "orpheus"
    except Exception as exc:
        print(f"Warning: Orpheus TTS unavailable ({exc}); falling back to Kokoro af_heart audio.", file=sys.stderr)
        if fallback_wav and fallback_wav.exists():
            return fallback_wav, "kokoro_fallback"
        return None, "unavailable"


def assemble_final_1080p(
    segment_paths: list[Path],
    audio_path: Path | None,
    final_mp4: Path,
    *,
    dry_run: bool = False,
) -> Path:
    """Concatenate rendered 1080p segments and mux Kokoro af_heart audio."""
    if dry_run:
        print(f"[DRY RUN] Would concat {len(segment_paths)} segments and mux {audio_path or '(no audio)'} -> {final_mp4}")
        return final_mp4

    concat_list = final_mp4.parent / "concat_list.txt"
    concat_list.write_text("\n".join(f"file '{p.resolve()}'" for p in segment_paths) + "\n", encoding="utf-8")
    cmd = ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_list)]
    if audio_path and audio_path.exists():
        cmd.extend(["-i", str(audio_path), "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest"])
    else:
        cmd.extend(["-c:v", "copy"])
    cmd.append(str(final_mp4))
    subprocess.run(cmd, check=True)
    return final_mp4


def main() -> int:
    parser = argparse.ArgumentParser(description="Kaggle T4 x2 hybrid render worker for The Curiosity Catalogue.")
    parser.add_argument("--input-dir", type=Path, default=Path("/kaggle/input/curiosity-job-input"))
    parser.add_argument("--output-dir", type=Path, default=Path("/kaggle/working/output"))
    parser.add_argument("--model-id", default=DEFAULT_IMAGE_MODEL)
    parser.add_argument("--video-model-id", default=DEFAULT_VIDEO_MODEL)
    parser.add_argument("--voice", default=DEFAULT_TTS_VOICE, help="Kokoro fallback voice (locked: af_heart)")
    parser.add_argument("--tts-backend", choices=["auto", "orpheus", "kokoro"], default="auto", help="Audio synthesis backend")
    parser.add_argument("--orpheus-model", default=DEFAULT_ORPHEUS_MODEL)
    parser.add_argument("--orpheus-voice", default=DEFAULT_ORPHEUS_VOICE)
    parser.add_argument("--repetition-penalty", type=float, default=DEFAULT_ORPHEUS_REPETITION_PENALTY)
    parser.add_argument("--dry-run", action="store_true", help="Plan and validate without GPU generation")
    args = parser.parse_args()

    render_backend = os.environ.get("RENDER_BACKEND", "kaggle").strip().lower()
    use_orpheus = args.tts_backend == "orpheus" or (args.tts_backend == "auto" and render_backend != "cloudflare")

    meta, scenes = load_scenes_plan(args.input_dir)
    style_lock = str(meta.get("style_lock") or "")
    est_min = float(meta.get("estimated_duration_minutes") or max(1.0, len(scenes) * 3.0 / 60.0))
    max_anim = compute_max_animated(est_min)
    anim_count = sum(1 for sc in scenes if sc.get("animate"))
    if anim_count > max_anim:
        raise ValueError(
            f"scenes.json exceeds dynamic animate budget: {anim_count} animated > max_animated={max_anim} "
            f"(estimated_duration_minutes={est_min:.2f})"
        )

    print(
        f"Loaded {len(scenes)} scenes | est_duration={est_min:.2f}m | "
        f"max_animated={max_anim} | animate=true: {anim_count} | static: {len(scenes) - anim_count} | "
        f"voice={args.voice}"
    )

    frames_dir = args.output_dir / "frames"
    clips_dir = args.output_dir / "clips"
    segs_dir = args.output_dir / "segments"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    segs_dir.mkdir(parents=True, exist_ok=True)

    frame_paths = generate_static_frames(scenes, style_lock, frames_dir, model_id=args.model_id, dry_run=args.dry_run)
    generate_animated_clips(scenes, frames_dir, clips_dir, video_model_id=args.video_model_id, dry_run=args.dry_run)

    seg_paths: list[Path] = []
    for idx, (sc, frame_path) in enumerate(zip(scenes, frame_paths), start=1):
        sid = int(sc.get("scene_id") or sc.get("beat_id") or idx)
        clip_path = clips_dir / f"clip_{sid:02d}.mp4" if sc.get("animate") else None
        out_seg = segs_dir / f"seg_{sid:03d}.mp4"
        dur = float(sc.get("duration_sec") or 3.0)
        cmd = build_scene_ffmpeg_cmd(scene=sc, frame_path=frame_path, clip_path=clip_path, duration_sec=dur, out_seg=out_seg)
        if not args.dry_run:
            subprocess.run(cmd, check=True)
        seg_paths.append(out_seg)

    fallback_audio = args.input_dir / "master_audio.wav"
    audio_path: Path | None = fallback_audio if fallback_audio.exists() else None
    tts_used = "kokoro_fallback" if audio_path else "none"
    if use_orpheus:
        orpheus_wav, tts_used = synthesize_audio_orpheus(
            scenes,
            args.output_dir / "master_audio_orpheus.wav",
            model_id=args.orpheus_model,
            voice=args.orpheus_voice,
            repetition_penalty=args.repetition_penalty,
            fallback_wav=audio_path,
            dry_run=args.dry_run,
        )
        if orpheus_wav is not None:
            audio_path = orpheus_wav
    print(f"Audio backend selected: {tts_used}")

    assemble_final_1080p(seg_paths, audio_path, args.output_dir / "final_1080p.mp4", dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
