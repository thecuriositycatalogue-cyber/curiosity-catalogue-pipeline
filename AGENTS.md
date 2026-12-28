# AGENTS.md — Curiosity Catalogue Pipeline

## Hard Constraints
- **$0 cost, 100% CPU only:** Primary runner is Public GitHub Actions (`ubuntu-latest`), with Modal CPU backup (`modal_worker/render_modal.py`). Never introduce GPU dependencies or paid AI APIs.
- **YouTube API quota:** Daily long-form (`cloud_render.yml`) + 3x daily Shorts (`daily_shorts.yml`) must stay safely within YouTube's free 10,000 units/day quota.
- **Voice & TTS stability:** Preserve `assets/voice_ref.wav` (Chris) and Chatterbox-Turbo anti-hallucination settings (`kaggle_worker/voice_prosody.py`) plus duration-drift retry guards in `kaggle_worker/worker.py` and `scripts/shorts_factory.py`.
- **QA & packaging gates:** Never bypass `scripts/qa_gate.py`, `preflight.py`, or exact timeline chapter matching in `scripts/packaging.py`.
- **No secrets in repo:** Never commit API keys, OAuth tokens, or private credentials.

## Key Files
- Core rendering & voice: `kaggle_worker/worker.py`, `kaggle_worker/voice_prosody.py`, `kaggle_worker/ai_scene_composer.py`
- Shorts, packaging & QA: `scripts/shorts_factory.py`, `scripts/qa_gate.py`, `scripts/packaging.py`, `scripts/cpu_thumbnails.py`, `scripts/upload_youtube.py`, `scripts/refill_queue.py`, `preflight.py`
- Config & agent skills: `config/render_spec.json`, `config/growth_spec.json`, `.agents/skills/`
- Workflows: `.github/workflows/cloud_render.yml`, `daily_shorts.yml`, `finish_upload.yml`, `preflight.yml`, `refresh_thumbnails.yml`, `test_1min.yml`

## v2 Integration (curiosity-catalogue-v2 -> this repo)
- Dual-engine TTS: `TTS_ENGINE=qwen3_tts` in `kaggle_worker/worker.py` uses pure-C Qwen3-TTS (`voice_prosody.synthesize_qwen3_tts`, env `QWEN3_TTS_BIN`/`QWEN3_QVOICE_PATH`) with automatic whole-file Chatterbox fallback; default stays `chatterbox`.
- Word-level captions: `scripts/generate_captions.py` (faster-whisper `word_timestamps`) — do NOT add `stable-ts[fw]` (its whisper->numba->llvmlite chain breaks on Python >=3.10; this caused the v2 CI failure).
- Mastering: `scripts/audio_mix.py` FFmpeg `loudnorm` -14 LUFS (EBU R128 equivalent).
- Full-body acting: `scripts/action_director.py` enrichment runs in both Kaggle (`ai_scene_composer.py`) and GH Actions (`generate_frames.py`) paths; enforced by `acting_anti_head_bob` in `scripts/qa_gate.py`.
- Closed-loop growth: `scripts/refill_queue.py` feeds `ideas/latest_outliers.json` + `ideas/latest_analytics.json` (weekly_growth_loop) into topic refill prompts; thumbnail size gate uses only the 2MB cap + rgb_std blank check (no 15KB floor).

## Coding & Review Rules (Ponytail Mode)
- Make the smallest complete diff; check all callers before changing shared functions, and prefer deleting dead code over adding wrappers or speculative config.
- Add or update a targeted test in `tests/` whenever modifying risky logic (TTS guards, chapter matching, queue refill, upload/packaging, or QA gates).
- Before pushing, run `pytest` on relevant `tests/` files and `python3 preflight.py` (or `py_compile` on touched scripts).
- End replies with 1–2 lines noting what was skipped or not checked and any risk to know.
