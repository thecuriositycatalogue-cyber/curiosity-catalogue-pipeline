---
name: yt-upload
description: >-
  Authenticate with YouTube Data API v3 and upload a finished long-form video
  bundle (_final.mp4, _thumb_A.png, _captions.srt, _package.md) for The
  Curiosity Catalogue / Zenn using resumable 4 MB chunked upload. Locks en-US
  metadata and audio, defaults notifySubscribers=False for cold US seeding, and
  supports --schedule for US peak windows (12:00 PM-4:00 PM EST / 10:30 PM-2:30
  AM IST). Use when asked to authenticate the YouTube channel or upload/publish
  a rendered video.
---

# yt-upload

Authenticate your YouTube channel and upload rendered **The Curiosity Catalogue** / Zenn video bundles via `~/youtube-channel/scripts/upload_youtube.py` and the official YouTube Data API v3.

## One-Time Channel Authentication

1. Ensure your Google Cloud OAuth 2.0 Desktop credentials exist at:
   `~/youtube-channel/client_secrets.json`
2. Run:
   ```bash
   ~/youtube-channel/.venv/bin/python ~/youtube-channel/scripts/upload_youtube.py --auth-only
   ```
   This caches refreshable credentials in `~/youtube-channel/token.json` (override with `--token <path>`) and calls `youtube.channels().list(part="snippet", mine=True)` to print the connected **Channel Title** and **Channel ID**.

## Pre-Upload Checklist

Verify the bundle exists in `~/youtube-channel/output/`:
- `<slug>_final.mp4`
- `<slug>_thumb_A.png` (or `<slug>_thumbnail.png`), plus `_thumb_B.png` / `_thumb_C.png` for YouTube Studio Test & Compare
- `<slug>_captions.srt`
- `<slug>_package.md`

Run a dry run first to confirm metadata, chapters, tags, and file resolution:
```bash
~/youtube-channel/.venv/bin/python ~/youtube-channel/scripts/upload_youtube.py --slug <slug> --dry-run
```

## Upload Commands (Default: `private`, `en-US`, `notifySubscribers=False`)

Upload as private draft (default):
```bash
~/youtube-channel/.venv/bin/python ~/youtube-channel/scripts/upload_youtube.py --slug <slug>
```

Schedule for the next US peak window (**12:00 PM – 4:00 PM EST** / **10:30 PM – 2:30 AM IST**):
```bash
~/youtube-channel/.venv/bin/python ~/youtube-channel/scripts/upload_youtube.py --slug <slug> --schedule
```
Or pass an explicit time (`--schedule "2026-12-18 13:00"`, `--schedule 14:00`, or an ISO-8601 timestamp). `--schedule` enforces `privacyStatus="private"` with `status.publishAt` in UTC as required by YouTube Data API v3.

### Upload Defaults & US Audience Seeding Rules
- **US English Lock:** Explicitly sets `snippet.defaultLanguage = "en-US"` and `snippet.defaultAudioLanguage = "en-US"` on every upload, and attaches the clean English `_captions.srt` track (`language="en-US"`) **without** auto-translating metadata into other languages.
- **Playlist Auto-Linking (`--playlist`):** Automatically matches topic tags/category from `_package.md` (e.g., `Brain & Focus`, `Human Behavior`, `Evolutionary Psychology`) or accepts `--playlist "<Name>"` (or `--playlist none` to skip). Checks existing playlists via `playlists().list(mine=True)`, creates the playlist if missing via `playlists().insert`, and links the video immediately via `playlistItems().insert`.
- **First-Comment Hook (`--post-comment`):** Pass `--post-comment` on public uploads (or run `--comment-only --video-id <ID>` after a scheduled video publishes) to post the curiosity-hook discussion question from `_package.md` via `commentThreads().insert`.
- **Codespaces Secrets Fallback:** If `client_secrets.json` or `token.json` are absent on disk, `upload_youtube.py` automatically loads `YOUTUBE_CLIENT_SECRETS_JSON` and `YOUTUBE_TOKEN_JSON` from environment variables (GitHub Codespaces Secrets) and refreshes updated tokens cleanly.
- **Cloud Offload (`scripts/cloud_render.sh`):** Run `bash ~/youtube-channel/scripts/cloud_render.sh <slug> --schedule` to render 1080p + 3 thumbnails on an 8-core GitHub Codespace, upload & verify on **The Curiosity Catalogue**, purge heavy temp render files, and auto-delete the Codespace by default (`--delete-after`, or pass `--keep-stopped` to retain it stopped) to eliminate idle 32 GB storage burn.
- **Cold US Browse/Suggested Seeding (`notifySubscribers=False`):** Defaults `notifySubscribers=False` (unchecking *"Publish to subscriptions feed and notify subscribers"*) for the first 3 uploads so YouTube seeds new stickman videos directly into cold US Browse/Suggested audiences instead of old inactive subscribers. Pass `--notify-subscribers` only after the first 3 uploads if subscriber notifications are desired.
- **Resumable Chunks & Bundle:** Uses 4 MiB resumable chunks (`MediaFileUpload(..., chunksize=1024*1024*4, resumable=True)`) with exponential backoff retries, prints connected Channel Title & ID, uploads `_final.mp4`, attaches `_thumb_A.png`, uploads `_captions.srt`, and populates title, SEO description, chapters, and tags from `_package.md`.
- **Privacy:** Defaults to `--privacy private` unless `--schedule` (which requires `private` + `publishAt`) or `--privacy unlisted|public` is explicitly requested.
