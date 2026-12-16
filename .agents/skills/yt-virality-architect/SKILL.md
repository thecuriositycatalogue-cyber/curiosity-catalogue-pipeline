---
name: yt-virality-architect
description: >-
  Mandatory Pre-Render Virality Audit (scored 1-100) for 9-14 minute stickman
  explainers on The Curiosity Catalogue before zenn-longform runs TTS or FFmpeg
  rendering. Evaluates 5 weighted pillars and enforces an Auto-Rewrite Rule
  whenever any pillar scores below 8/10.
---

# yt-virality-architect

Pre-render virality & retention gate for **The Curiosity Catalogue** (9–14 minute stickman explainers).

**Mandatory Gate Rule:** Run this full Pre-Render Virality Audit **after** script, storyboard (`[ON SCREEN: ...]` / `beats.json` plan), and 3-variant Title/Thumbnail packaging are drafted — and **strictly BEFORE** `zenn-longform` runs TTS (`kokoro-onnx` / `edge-tts`), `audio_mix.py`, SVG rasterization, or FFmpeg segment rendering.

## 0. Historical US Retention Feedback Loop (`pull_analytics.py`)

Before scoring or rewriting a new script, check real channel performance from YouTube Studio Analytics:
1. Run (or inspect the latest output of):
   ```bash
   ~/youtube-channel/.venv/bin/python ~/youtube-channel/scripts/pull_analytics.py
   ```
2. Read `~/youtube-channel/ideas/latest_analytics.md` (and `latest_analytics.json` if needed) to review the trailing 28-day **views**, **averageViewDuration**, **averageViewPercentage**, and **United States (`US`) watch-time share (%)** per video.
3. **Calibration Rules:**
   - **Double down on winners:** Mirror the hook structure, topic framing, and pacing cadence of past videos with the highest **US watch-time share (%)** and **averageViewPercentage** (`>= 45%–50%+`).
   - **Correct US retention leaks:** If past videos show low US watch-time share or weak retention (`< 40%`), enforce stricter US cultural relevance in the `0:00–0:30` hook, faster pattern interrupts (`25–35s`), and tighter curiosity-gap packaging during this audit.

---

## 1. The 5 Weighted Pillars (Total Score: 1–100)

Score each pillar from **0 to 10** based on concrete evidence in the packaging, spoken script, and storyboard. Compute the weighted total (1–100):

$$\text{Total} = \text{round}(P_1 \times 2.5 + P_2 \times 2.5 + P_3 \times 2.0 + P_4 \times 1.5 + P_5 \times 1.5)$$

### Pillar 1 — Curiosity Gap & Packaging Alignment (`25%`, `P1 × 2.5`, max 25 pts)
- **What passes (8–10):**
  - Title + thumbnail form **one unified curiosity gap** tailored to cold non-subscribers on US Browse/Suggested feeds.
  - **Zero clickbait mismatch:** The video delivers on the exact promise of the title and thumbnail, optimizing for **watch-time share** rather than hollow CTR.
  - Thumbnail uses **<= 3 words** with zero word duplication against the title, crisp contrast at mobile feed size, and clear stickman expression/prop tension.
  - Strictly natural American English (`behavior`, `realize`, `color`, `gray`, `$`, imperial units).
  - Run `python3 ~/youtube-channel/.agents/skills/yt-package/title.py` to lint truncation (`<= 60` desktop, crisp `<= 40` mobile hook) and duplication.

### Pillar 2 — 0:00–0:30 Hook Velocity (`25%`, `P2 × 2.5`, max 25 pts)
- **What passes (8–10):**
  - **0:00–0:05 Click Confirmation:** Immediately confirms the exact premise the viewer clicked for in the first sentence.
  - **Zero Channel Intros:** No "welcome back," no channel bumper, no subscribe pitch, no "before we dive in."
  - **Immediate Psychological Paradox:** Introduces a sharp counter-intuitive tension or relatable US daily-life mirror (burnout, commute autopilot, phone scroll, workplace behavior) within the first 15 seconds.
  - **Payoff Loop Open by 0:25:** Explicitly plants the central mystery/payoff question by second 25 so leaving before the answer feels uncomfortable.
  - Score hook options with `python3 ~/youtube-channel/.agents/skills/yt-script/hookscore.py` when comparing candidates.

### Pillar 3 — Pattern-Interrupt Pacing (`20%`, `P3 × 2.0`, max 20 pts)
- **What passes (8–10):**
  - Storyboard shifts **stickman framing, visual props, stage color/environment, or narrative stakes every 25–45 seconds** (on top of the 2.5–3.5s beat illustration cadence) to hold average retention **above ~50%**.
  - **Character Motion Check (Hard Reject for Static Beats):** Every beat in `beats.json` MUST carry an `action` tag (`talking_gesture`, `walking`, `thinking_scratch`, `slumped_tired`, `frantic_typing`, `pointing_chart`, `shocked_lean`) generating **3 articulated pose keyframes** (`beat_XXXX_f1.svg`..`_f3.svg` cycled every `0.35s`) plus layered character/prop entrance or speech motion. **Any storyboard or beat list with static single-frame beats is automatically rejected and fails Pillar 3 (`< 8/10`) until 3-frame action tags are assigned.**
  - No monotonous multi-minute stretches of identical poses, abstract narration without visual metaphors, or filler recaps.
  - Visual cues explicitly pair stickman poses, callouts (`red_arrow`, `speech_bubble`, `badge_check`/`badge_cross`), and stage shifts with rising narrative tension.

### Pillar 4 — Re-Hook Transitions (`15%`, `P4 × 1.5`, max 15 pts)
- **What passes (8–10):**
  - **Every act transition** (Act 1→2, Act 2→3, Act 3→4) **closes one mini-loop** (giving a partial insight) while immediately **opening a stronger next-act question** or raising stakes ("Which explains X — except when researchers at Stanford tested Y, everything broke...").
  - Zero "chapter wrap-up" dead air that signals a viewer it is safe to click away.

### Pillar 5 — Session & Satisfaction Payoff (`15%`, `P5 × 1.5`, max 15 pts)
- **What passes (8–10):**
  - Delivers a crisp, emotionally and intellectually satisfying **"aha" resolution** that answers the 0:25 payoff loop cleanly.
  - **Session Bridge:** Transitions directly from the final insight into a tightly related follow-up curiosity loop on **The Curiosity Catalogue** (setting up an end-screen click without a generic "like and subscribe" sign-off).

---

## 2. Auto-Rewrite Rule (Hard Pre-Render Gate)

1. **Threshold:** Every individual pillar **MUST score >= 8/10** (minimum passing score: **80/100** with zero sub-8 pillars).
2. **If ANY pillar scores `< 8/10`:**
   - **STOP.** Do **not** run `kokoro-onnx` TTS, `audio_mix.py`, SVG rasterization, or FFmpeg rendering.
   - **Automatically rewrite** the weak element(s) before proceeding:
     - `P1 < 8`: Rewrite the title(s), thumbnail <= 3-word overlay, or thumbnail visual brief so the open loop is sharper, non-duplicative, and 100% aligned with the script's true payoff.
     - `P2 < 8`: Rewrite the 0:00–0:30 script and beat cues to confirm the click in <= 5s, cut any intro/throat-clearing, sharpen the psychological paradox, and open the payoff loop by 0:25.
     - `P3 < 8`: Re-choreograph the storyboard to inject stickman framing changes, prop/diagram swaps, stage shifts, or stake escalations every 25–45 seconds across weak stretches, and replace any static single-frame beats with 3-frame `action` tags (`talking_gesture`, `walking`, `thinking_scratch`, `slumped_tired`, `frantic_typing`, `pointing_chart`, `shocked_lean`) + layered motion cues.
     - `P4 < 8`: Rewrite act-boundary sentences so every transition closes a mini-loop and opens a stronger next-act question.
     - `P5 < 8`: Strengthen the "aha" payoff synthesis and rewrite the closing 20 seconds into a natural follow-up curiosity bridge for **The Curiosity Catalogue**.
3. **Also verify US Localization:** Ensure all rewritten spoken lines, SVG marker labels, and thumbnail overlays strictly use American English spelling (`behavior`, `realize`, `color`, `gray`), USD (`$`), imperial units (`miles`, `pounds`, `Fahrenheit`), and relatable US cultural / Western study examples (Stanford, Harvard, MIT, American workplace/commute/digital fatigue).
4. **Re-audit** all 5 pillars after rewriting. Only proceed to TTS & FFmpeg rendering once **all 5 pillars score >= 8/10**.

---

## 3. Audit Report Format

Output a concise Pre-Render Virality Audit block before unlocking `zenn-longform` TTS & rendering:

```markdown
## Pre-Render Virality Audit — <slug>
- **Packaging (Title + Thumb A/B/C):** ...
- **Estimated Runtime / Word Count:** ~MM:SS (N words)

| Pillar | Weight | Score (/10) | Weighted Pts | Diagnosis |
|---|---:|---:|---:|---|
| 1. Curiosity Gap & Packaging Alignment | 25% | X/10 | XX.X | ... |
| 2. 0:00–0:30 Hook Velocity | 25% | X/10 | XX.X | ... |
| 3. Pattern-Interrupt Pacing | 20% | X/10 | XX.X | ... |
| 4. Re-Hook Transitions | 15% | X/10 | XX.X | ... |
| 5. Session & Satisfaction Payoff | 15% | X/10 | XX.X | ... |
| **TOTAL** | **100%** | — | **XX/100** | **PASS / AUTO-REWRITE TRIGGERED** |

### Auto-Rewrites Applied (if any pillar < 8/10)
- ...

### Gate Status
- **APPROVED FOR TTS & RENDER** (All 5 pillars >= 8/10)
```
