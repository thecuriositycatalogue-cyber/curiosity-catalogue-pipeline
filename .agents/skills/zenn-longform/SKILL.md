---
name: zenn-longform
description: >-
  End-to-end 16:9 long-form YouTube video production pipeline for The Curiosity
  Catalogue / Zenn channel (9-14 min runtime, US audience localization,
  mandatory yt-virality-architect Pre-Render Virality Audit, reference
  calibration, kokoro-onnx primary offline US narrator + edge-tts fallback,
  procedural SFX/ambience, locked stickman SVG component library, resumable
  FFmpeg segment rendering, 3x3 QA contact sheet, and 3-thumbnail A/B Test &
  Compare bundle). Use whenever asked to create, script, illustrate, voice, or
  render a long-form stickman YouTube video.
---

# Zenn Long-Form Production Pipeline (`16:9`) — The Curiosity Catalogue

Produce a complete, upload-ready 16:9 long-form YouTube video for **The Curiosity Catalogue** inside `~/youtube-channel/` using US audience localization, the mandatory `/yt-virality-architect` pre-render audit, reference-calibrated style rules, locked stickman SVG components, offline `kokoro-onnx` narration, procedural SFX mixing, resumable low-RAM FFmpeg segment rendering, and a 3-thumbnail A/B bundle.

## 1. Mandatory Reference Calibration Rule

Before generating any script, audio, or SVG frame:
1. Check `~/youtube-channel/reference/videos/`, `~/youtube-channel/reference/frames/`, and `~/youtube-channel/reference/audio/`.
2. Whenever reference files exist, run:
   ```bash
   ~/youtube-channel/.venv/bin/python ~/youtube-channel/scripts/analyze_reference.py
   ```
   Also inspect representative frames in `reference/frames/` directly to verify character eye/mouth expressions, marker callout placement, and act-level storytelling beats.
3. Read `~/youtube-channel/reference/STYLE_PROFILE.json`. Enforce every measured spec (background hex codes, ground strip height/color, stroke thickness, character head-to-body ratio, accent marker colors, shot duration, speaking WPM, inter-sentence pause durations, pitch/LUFS targets, ambient music dB, hook/act/payoff rhythm).
4. Where `STYLE_PROFILE.json` fields are empty (no reference clips supplied yet), apply the **Zenn Baseline Defaults** below.

## 2. Zenn Baseline Defaults

### Runtime & Pacing
- **Strict runtime:** **9 to 14 minutes** (target **11 to 13 minutes**, never exceeding `14:59`).
- **Word budget:** ~**1,650–1,950 words** at ~**150 WPM**.
- **Visual cut cadence:** Story-specific SVG illustration every **2.5–3.5 seconds** (roughly 190–300 distinct SVG scenes per 11–13 min video, overridden by `average_shot_duration_sec` in `STYLE_PROFILE.json` if calibrated).

### US Audience Localization (The Curiosity Catalogue)
Every video is engineered for Tier-1 United States audience watch time and US Browse/Suggested watch-history clusters:
- **Strict American English:** Write all spoken scripts, on-screen SVG text/callout labels, captions, titles, descriptions, and thumbnail overlays in natural American English:
  - **US spelling only:** `behavior`, `realize`, `color`, `gray`, `analyze`, `center`, `program`, `defense` (never UK variants like `behaviour`, `realise`, `colour`, `grey`).
  - **US currency & units:** Always use USD (`$`) and imperial measurements (`miles`, `pounds`, `feet`, `Fahrenheit` / `°F`).
- **Relatable US Cultural Framing:** Anchor abstract concepts in everyday American life:
  - American workplace and burnout dynamics (9-to-5 corporate grind, Slack/email overload, hustle culture, endless meetings).
  - Daily US commute routines (interstate traffic, morning drive-thru coffee, suburban errands).
  - Digital attention fatigue (late-night scrolling, smartphone notification loops, algorithmic feeds).
  - Credible Western psychology and neuroscience research (such as Stanford, Harvard, MIT, Yale, and APA studies — citing only verified real studies and figures).

### Storytelling & 3-Variant A/B Packaging Workflow
1. **Outlier research (`/yt-viral` / `/yt-outliers`):** Collect niche outliers and rank by multiple over channel median using `python3 ~/youtube-channel/.agents/skills/yt-viral/swipe.py`.
2. **Script & hooks (`/yt-script`):**
   - Read `~/youtube-channel/.agents/skills/templates/voice.md` (if customized) and `STYLE_PROFILE.json`.
   - Write **5 hook options** against `~/youtube-channel/.agents/skills/yt-script/hooks.json`, score all 5 with `python3 ~/youtube-channel/.agents/skills/yt-script/hookscore.py`, and select the strongest hook.
   - Confirm the click in the first 5 seconds, skip channel intros completely, present an immediate psychological paradox, and open a clear payoff loop by second 25.
   - Structure the body into **4 escalating acts** with **pattern interrupts** (stickman framing, visual prop, stage, or stake shifts every 25–45 seconds, plus major act shifts every ~2.5 minutes), **re-hook transitions** at every act boundary (closing one mini-loop while opening a stronger next-act question), and a clear "aha" **session payoff** bridging naturally to a related follow-up topic on **The Curiosity Catalogue**.
   - Annotate every beat with `[ON SCREEN: ...]` visual cues and keep total spoken length strictly between 9:00 and 14:00 (target 11:00–13:00).
3. **Retention check (`/yt-retention`):** Audit pacing for 0:30 drop-off risk, filler, or unillustrated stretches.
4. **3-Thumbnail & Title A/B Bundle (`/yt-package`):**
   - Generate 10 curiosity-gap title+thumbnail pairings and score via `python3 ~/youtube-channel/.agents/skills/yt-package/title.py`.
   - Keep the **top 3 curiosity-gap titles** and render **3 distinct `1280x720` MS Paint stickman thumbnail PNGs** (`_thumb_A.png`, `_thumb_B.png`, `_thumb_C.png`), each with **<= 3 words**, high-contrast flat fills, US English spelling, and zero text duplication against its paired title—ready for YouTube Studio's **Test & Compare**.
5. **Chapters, SEO, Playlist & Community Post (`/yt-chapters`, `/yt-seo`, `/youtube-seo-optimizer`):**
   - Generate `~/youtube-channel/output/<slug>_captions.srt` from sentence audio timings.
   - Validate timestamps with `python3 ~/youtube-channel/.agents/skills/yt-chapters/chapters.py output/<slug>_captions.srt` (`00:00` start, >= 3 chapters, >= 10s each).
   - Write the Top 3 A/B Title+Thumbnail pairings, SEO description, validated chapters, tags, `## Playlist` (matched to e.g. `Brain & Focus`, `Human Behavior`, `Evolutionary Psychology`), `## First Comment Hook` (curiosity discussion question for `--post-comment`), and a ready-to-paste **`## Community Post (Poll + Image Teaser)`** (with 3–4 poll options and an image-teaser caption linking to the new video URL) into `~/youtube-channel/output/<slug>_package.md`.
6. **Mandatory Pre-Render Virality Audit (`/yt-virality-architect`):**
   - **Hard Gate:** Before running TTS (`kokoro-onnx` / `audio_mix.py`) or FFmpeg rendering, invoke `/yt-virality-architect` to score the draft script, storyboard, and packaging from **1–100** across all 5 weighted pillars (Curiosity Gap & Packaging Alignment 25%, 0:00–0:30 Hook Velocity 25%, Pattern-Interrupt Pacing 20%, Re-Hook Transitions 15%, Session & Satisfaction Payoff 15%).
   - **Auto-Rewrite Rule:** If **any** pillar scores below **8/10**, automatically rewrite the weak hook, act transition, storyboard pacing, or thumbnail overlay and re-audit until **all 5 pillars score >= 8/10** before generating TTS audio or rendering video segments.

### Reusable Zenn Stickman SVG Component Library (`1920x1080`)
Compose every scene from `~/youtube-channel/assets/components/` (see `components_manifest.json`) so the stickman looks identical from `0:00` to `13:00`:
- **Strict ink & fill rules:** Uniform **`4px` `#000000` strokes**, flat solid fills only (**zero gradients**, **zero drop shadows**, **zero blur filters**).
- **Locked stickman proportions (`400x520` box):** Head center `(200, 120)` radius `58`, hip `y=345`, feet `y=500`. On a `1920x1080` stage (`ground_y=920`), placing a pose at `translate(x, 420)` plants the stickman's feet directly on the ground strip.
- **Poses & True 30 fps Parametric Stickman Rig:** Base pose references live in `assets/components/poses/` (`neutral.svg`, `curious.svg`, `shocked.svg`, `pointing.svg`, `thinking.svg`, `celebrating.svg`, `stressed.svg`). For rendering, `scripts/render_video.py` drives an articulated **`cairocffi` parametric stickman rig at true `30 fps`** with cosine-eased joint angles (head tilt, periodic eye blinks, 2-segment shoulders/elbows/hands, torso lean, and walking leg stride) across 7 action states:
  - Supported `action` tags: `talking_explain` (or `talking_gesture`), `walking_in` (or `walking`), `thinking_scratch`, `slumped_exhausted` (or `slumped_tired`), `frantic_typing`, `pointing_chart`, `shocked_recoil` (or `shocked_lean`).
  - **Audio-Driven RMS Speech Sync:** `render_video.py` reads the 30 Hz RMS amplitude envelope of each beat's `edge-tts` `.mp3` (or narration `.wav`) clip so mouth aperture, hand gesture energy, head nods, and subtle `2–4px` body bounce sync naturally to spoken syllables and pause cleanly during silence.
- **Separated Background & 30 fps Character Layers:** Render each beat's `1920x1080` stage background PNG once per beat/stage and hash-cache `560x420` prop/chart and `310x100` arrow surfaces (`projects/<slug>/cache/` + `scenes/beat_XXXX_bg.png`) so heavy SVGs are never re-rasterized per frame. At `30 fps`, composite smooth cosine-eased prop/arrow slide & scale-in animations alongside:
  - **Entrance/Exit:** Smooth cosine-eased slide-in from left or right (`entrance: "slide_left" | "slide_right" | "none"`), plus `0.25s` pose cross-fades between consecutive same-side beats.
  - **Idle/Speech:** Audio-gated vertical bounce (`2–4px`) and articulated gesture amplitude synced to RMS syllable peaks.
  - **Stress/Fatigue:** High-frequency micro-shake (`frantic_typing` / `shocked_recoil`) for overwhelm/dopamine overload, or progressive downward posture slump (`slumped_exhausted`) for mental exhaustion.
- **Callouts (`assets/components/callouts/`):** `speech_bubble.svg`, `red_arrow.svg`, `badge_check.svg`, `badge_cross.svg`, plus bold red (`#E53935`) and black (`#000000`) marker labels inside the frame.
- **Stages (`assets/components/stages/`):**
  - `stage_white_grey.svg` (`#FFFFFF` + `#808080` strip)
  - `stage_white_green.svg` (`#FFFFFF` + `#4CA62B` strip)
  - `stage_white_tan.svg` (`#FFFFFF` + `#C69C6D` strip)
  - `stage_sky.svg` (`#6CA6DC` sky + `#4CA62B` strip)
  - `stage_space_navy.svg` (`#1E3563` space/brain navy)
- **No burned-in bottom subtitles:** Never render bottom caption bars or subtitle text onto video frames; export `~/youtube-channel/output/<slug>_captions.srt` instead.

### Voice, `beats.json` Schema & SFX Mixing
1. **Primary Offline US Documentary Narrator (`kokoro-onnx`):**
   - Synthesize sentence-by-sentence in `~/youtube-channel/.venv/bin/python` using `kokoro-onnx` (`~/youtube-channel/assets/models/kokoro-v1.0.onnx` + `voices-v1.0.bin`, voice `am_adam` or `am_michael`, `speed=1.03`, `lang="en-us"`) via `audio_mix.py` (`synthesize_tts` / `--tts-text`) into `~/youtube-channel/projects/<slug>/audio/sent_XXXX.wav`.
   - **Fallback:** If `kokoro-onnx` fails or model files are unavailable, `audio_mix.py` automatically falls back to `edge-tts` (`--voice en-US-AndrewNeural --rate=+3%`).
   - Normalize narration to **`-14 LUFS`** and measure exact durations with `ffprobe` to build exact sentence timestamps for `_captions.srt` and `beats.json`.
2. **`beats.json` Schema:**
   Write `~/youtube-channel/projects/<slug>/beats.json` with exact timecoded entries:
   ```json
   {
     "slug": "example-slug",
     "total_duration_sec": 720.5,
     "beats": [
       {
         "beat_id": 1,
         "start_sec": 0.0,
         "duration_sec": 3.1,
         "act": 1,
         "text": "Narration sentence for this beat.",
         "stage": "stage_white_grey",
         "pose": "curious",
         "action": "talking_explain",
         "entrance": "slide_left",
         "scene_svg": "scenes/beat_0001_f1.svg",
         "scene_frames": [
           "scenes/beat_0001_f1.svg",
           "scenes/beat_0001_f2.svg",
           "scenes/beat_0001_f3.svg"
         ],
         "sfx": "whoosh",
         "sfx_events": [
           { "sfx": "pop", "offset_sec": 1.2 }
         ]
       }
     ]
   }
   ```
   Supported `sfx` names map to `~/youtube-channel/assets/sfx/`:
   - `whoosh` (`whoosh.wav`): scene transitions
   - `pop` (`pop.wav`): callout pop-ins
   - `ding` (`ding.wav`): insights / key takeaways
   - `scratch` (`scratch.wav`): plot twists / pattern interrupts
   - `thud` (`thud.wav`): dramatic reveals / big stats
   - `typewriter_tick` (`typewriter_tick.wav`): text/counter ticks
3. **Audio Mixing (`audio_mix.py`):**
   Concatenate sentence clips with calibrated pauses (`STYLE_PROFILE.json` or ~0.25–0.35s) into `narration.wav`, then run:
   ```bash
   ~/youtube-channel/.venv/bin/python ~/youtube-channel/scripts/audio_mix.py \
     --narration ~/youtube-channel/projects/<slug>/narration.wav \
     --beats ~/youtube-channel/projects/<slug>/beats.json \
     --out ~/youtube-channel/projects/<slug>/master_audio.wav
   ```
   This normalizes narration to **`-14 LUFS`**, layers `beats.json` SFX triggers at **`-16 dB`**, and loops `~/youtube-channel/assets/sfx/ambient_bed.wav` at **`-27 dB`**.

### Low-RAM Resumable 8-Core Segment Render & Visual QA
1. **Cached Background & Prop Rasterization:** Render each beat's `1920x1080` stage background PNG once (`scenes/beat_XXXX_bg.png` / `cache/`) plus cached `560x420` prop/chart and `310x100` arrow PNGs via `cairosvg`, and render the 3 `1280x720` thumbnails (`_thumb_A.png`, `_thumb_B.png`, `_thumb_C.png`).
2. **Parallel 30 fps Multi-Core Segment Assembly (`scripts/render_video.py`):**
   - Before rendering segments in `~/youtube-channel/projects/<slug>/segments/`, check for existing valid checkpoints:
     ```bash
     ~/youtube-channel/.venv/bin/python ~/youtube-channel/scripts/qa_check.py \
       --segments-dir ~/youtube-channel/projects/<slug>/segments \
       --total-segments <N>
     ```
   - If `seg_01.mp4`..`seg_05.mp4` already exist and pass `ffprobe` validation, resume from `seg_06.mp4` instead of restarting from scratch.
   - Run `~/youtube-channel/.venv/bin/python ~/youtube-channel/scripts/render_video.py --slug <slug>` to extract 30 Hz RMS speech envelopes from `audio/sent_XXXX.mp3` (or `narration.wav`), spawn `multiprocessing` workers across `os.cpu_count()` cores, draw the parametric `cairocffi` stickman rig + cosine-eased prop/arrow layers at true **`30 fps`**, pipe raw `bgr0` frames into FFmpeg (`-r 30 -threads 0 -c:v libx264 -preset ultrafast -crf 23 -pix_fmt yuv420p`), and concatenate with `master_audio.wav` into `~/youtube-channel/output/<slug>_final.mp4`.
3. **3x3 Visual QA Contact Sheet:**
   Run:
   ```bash
   ~/youtube-channel/.venv/bin/python ~/youtube-channel/scripts/qa_check.py --slug <slug>
   ```
   Inspect `~/youtube-channel/output/<slug>_qa_grid.png` (9 sampled frames with timestamps and 5% safe-margin guides) to verify framing, stroke quality, and text margins before upload.

## 3. Required Deliverables

Every production run writes to `~/youtube-channel/output/`:
1. `~/youtube-channel/output/<slug>_final.mp4` (`1920x1080`, 9–14 min, `-14 LUFS` audio, no burned-in subtitles)
2. `~/youtube-channel/output/<slug>_captions.srt` (accurate timecoded captions matching narration)
3. `~/youtube-channel/output/<slug>_qa_grid.png` (3x3 visual QA contact sheet)
4. `~/youtube-channel/output/<slug>_thumb_A.png`, `<slug>_thumb_B.png`, `<slug>_thumb_C.png` (`1280x720`, <= 3 words each, for Test & Compare)
5. `~/youtube-channel/output/<slug>_package.md` (Top 3 curiosity-gap A/B titles paired with Thumb A/B/C, SEO description, validated chapters starting at `00:00`, tags, category, privacy, `Playlist`, `First Comment Hook`, and ready-to-paste **Community Tab Poll + Image Teaser**).

## 4. Upload Handoff

Once deliverables, `_qa_grid.png`, and the `/yt-virality-architect` gate are verified, invoke `/yt-upload` or run:
```bash
~/youtube-channel/.venv/bin/python ~/youtube-channel/scripts/upload_youtube.py --slug <slug>
```
Uploads explicitly set `defaultLanguage="en-US"` and `defaultAudioLanguage="en-US"`, attach `_captions.srt` without auto-translating metadata, default `notifySubscribers=False` (for the first 3 cold-seeding uploads), and default to `private` unless `--schedule` is passed to target US peak windows (**12:00 PM – 4:00 PM EST** / **10:30 PM – 2:30 AM IST**) so you can attach `_thumb_B.png` and `_thumb_C.png` in YouTube Studio's Test & Compare before publishing.
