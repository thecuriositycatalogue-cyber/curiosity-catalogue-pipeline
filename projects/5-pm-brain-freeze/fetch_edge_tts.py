#!/usr/bin/env python3
"""Fetch sentence MP3 clips via edge-tts (en-US-AndrewNeural, +3%) into audio/sent_XXXX.mp3."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import edge_tts

PROJECT_DIR = Path.home() / "youtube-channel/projects/5-pm-brain-freeze"
VOICE = "en-US-AndrewNeural"
RATE = "+3%"


async def synth_one(sem: asyncio.Semaphore, idx: int, text: str, out_mp3: Path) -> None:
    if out_mp3.exists() and out_mp3.stat().st_size > 1024:
        return
    async with sem:
        for attempt in range(3):
            try:
                comm = edge_tts.Communicate(text, VOICE, rate=RATE)
                await comm.save(str(out_mp3))
                if out_mp3.exists() and out_mp3.stat().st_size > 512:
                    return
            except Exception as exc:
                if attempt == 2:
                    raise RuntimeError(f"edge-tts failed on sentence {idx}: {exc}") from exc
                await asyncio.sleep(1.0 + attempt)


async def main() -> None:
    sb = json.loads((PROJECT_DIR / "storyboard.json").read_text(encoding="utf-8"))
    audio_dir = PROJECT_DIR / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    sem = asyncio.Semaphore(5)
    tasks = [
        synth_one(sem, idx, s["text"], audio_dir / f"sent_{idx:04d}.mp3")
        for idx, s in enumerate(sb["sentences"], start=1)
    ]
    await asyncio.gather(*tasks)
    print(f"Synthesized {len(tasks)} edge-tts MP3 clips in {audio_dir}")


if __name__ == "__main__":
    asyncio.run(main())
