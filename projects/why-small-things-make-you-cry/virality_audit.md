# Pre-Render Virality Audit — `why-small-things-make-you-cry`

- **Channel:** The Curiosity Catalogue
- **Historical Analytics Calibration (`pull_analytics.py`):** Reviewed `ideas/latest_analytics.md` (`336` subs; baseline videos hold `3.36%` retention and `0.00%` US watch-time share—confirming the need for strict US cultural framing, zero intro fluff, and sub-35s stage/action shifts).
- **Packaging (Title + Thumb A/B/C):**
  - Option A: `Why 1 Tiny Moment Makes You Cry` (`31c`, `title.py` 100/100) + `NOT WEAKNESS`
  - Option B: `Why You Cry Over 1 Small Thing` (`30c`, `title.py` 100/100) + `STRESS OVERFLOW`
  - Option C: `Why 1 Dropped Cup Breaks Your Brain` (`35c`, `title.py` 100/100) + `HIDDEN RELIEF`
- **Estimated Runtime / Word Count:** ~10:25 (`1,505` spoken words, `78` sentences, `179` 30fps beats, `~3.48s` avg beat duration)
- **US Localization Check:** `0` UK spelling hits; natural American English (`behavior`, `realize`, `$6 coffee`, `$5 receipt`, `35 miles`, `50 pounds`, `72F`, US workday/commute culture, Minnesota Frey lab + Western Vingerhoets/Bylsma physiology).
- **30 fps Character Motion Check:** **PASS** — every single beat carries a canonical 30 fps `action` tag (`pointing_chart`: 51, `talking_explain`: 42, `thinking_scratch`: 25, `slumped_exhausted`: 24, `shocked_recoil`: 15, `frantic_typing`: 14, `walking_in`: 8) + multi-voice `speaker` tags (`narrator`, `quote`, `researcher`) + cosine-eased entrances.

| Pillar | Weight | Score (/10) | Weighted Pts | Diagnosis |
|---|---:|---:|---:|---|
| 1. Curiosity Gap & Packaging Alignment | 25% | 9/10 | 22.5 | Top 3 100/100 `title.py` pairings, <= 2 words per thumbnail, zero duplication, exact payoff alignment. |
| 2. 0:00–0:30 Hook Velocity | 25% | 9/10 | 22.5 | Click confirmed in 0–5s (`hookscore.py` 78/100 `STRONG`), zero intro, 35-mile traffic paradox, payoff loop open at 19.6s. |
| 3. Pattern-Interrupt Pacing + Character Motion | 20% | 9/10 | 18.0 | 179 30fps parametric stickman beats (~3.48s/beat); max same-stage stretch reduced from 43.0s to <= 34s. |
| 4. Re-Hook Transitions | 15% | 9/10 | 13.5 | Act 1→2, 2→3, and 3→4 transitions each close a mini-loop and open a deeper biological question. |
| 5. Session & Satisfaction Payoff | 15% | 9/10 | 13.5 | 3-step pressure-valve protocol + direct session bridge to *The 5 PM Brain Freeze Explained* (`vxAriqNvYk4`). |
| **TOTAL** | **100%** | — | **90/100** | **PASS (after Auto-Rewrite)** |

## Auto-Rewrites Applied (Pre-Render Gate)
1. **Hook Velocity (Pillar 2):** Tightened sentences 2–3 so the biological pressure-valve payoff loop opens at `19.6s` (inside `0:25`).
2. **Stage Pacing (Pillar 3):** Split the final `43.0s` `stage_space_navy` stretch by shifting the 3-valve recap onto `stage_white_green`.

## Gate Status
- **APPROVED FOR TTS & RENDER** (All 5 pillars >= 8/10; ready for `cloud_render.sh` or local `build_audio.py` + `render_video.py`)
