---
name: yt-outliers
description: >-
  Scan stickman psychology, evolutionary behavior, and curiosity-science seed
  channels plus high-velocity search queries with yt-dlp (no browser), flag
  >= 2.5x channel-median outliers, analyze psychological triggers, pitch 7
  original 9-to-14-minute stickman video ideas, and hand off to /zenn-longform.
  Use for "find viral topics", "outlier research", "what should we make next",
  or "/yt-outliers".
---

# yt-outliers

Find proven viral anomalies in the stickman psychology and curiosity-science niche, decode why they spiked, and turn them into ready-to-produce 9–14 minute Zenn video pitches.

## 1. Run the Outlier Scanner

Always run the headless `yt-dlp` scanner first (never launch a browser):
```bash
~/youtube-channel/.venv/bin/python ~/youtube-channel/scripts/scout_outliers.py
```
Use `--limit 15` for a quick check or `--limit 40` (default `40`, scanning 30–50 recent long-form videos `> 3 min` per seed channel in `~/youtube-channel/reference/seed_channels.json`).

Outputs saved automatically:
- `~/youtube-channel/ideas/latest_outliers.json`
- `~/youtube-channel/ideas/latest_outliers.md`

## 2. Analyze the Anomalies

Read `~/youtube-channel/ideas/latest_outliers.json` and `~/youtube-channel/ideas/latest_outliers.md`:
1. Focus on **Outlier Multiplier >= 2.5x** (`video_views / channel_median_views`) and the highest **views-per-day** search-query hits.
2. Identify the **psychological trigger** behind each top anomaly (curiosity gap, evolutionary mismatch, hidden social rule, self-diagnostic mirror, fear/regret aversion, counter-intuitive biology).
3. Cross-check against `~/youtube-channel/reference/STYLE_PROFILE.json` and `~/youtube-channel/.agents/skills/templates/voice.md` so every pitch fits Zenn's 16:9 stickman documentary voice.

## 3. Pitch 7 Original 9–14 Minute Video Ideas

Present **7 original 9-to-14-minute stickman video ideas** inspired by the winning structural patterns (never copy scripts or titles verbatim):
For each of the 7 ideas, include:
1. **Core premise & 4-act escalation angle** (fit for 11–13 min / ~1,650–1,950 words).
2. **2 high-CTR curiosity-gap titles** (linted with `python3 ~/youtube-channel/.agents/skills/yt-package/title.py`, <= 60 chars desktop / crisp mobile hook, <= 3-word thumbnail concept).
3. **20-second spoken hook** (~45–55 words), scored via `python3 ~/youtube-channel/.agents/skills/yt-script/hookscore.py`.
4. **Psychological trigger** mapped to the outlier pattern it builds on.

## 4. Handoff to `/zenn-longform`

Ask the user which of the 7 ideas to greenlight. As soon as one is chosen, hand the selected topic, winning title/thumbnail concept, and 20-second hook directly to `/zenn-longform` to begin reference calibration, full scripting, Kokoro-ONNX narration, stickman SVG composition, and resumable FFmpeg rendering.
