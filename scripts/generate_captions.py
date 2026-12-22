#!/usr/bin/env python3
"""Generate modern word-level ASS captions from Kokoro-ONNX audio using faster-whisper.

Uses CPU-friendly int8 inference (default model: base.en) to produce exact
word-level timestamps, groups words into fast 3-5 word chunks, and renders a
styled .ass subtitle file with bottom-center white bold text, thick black
outline/shadow, and active-word highlighting in bright yellow (#FFE600).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import re
import sys
from typing import Any

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = BASE_DIR / "output"
DEFAULT_WHISPER_MODEL = "base.en"
DEFAULT_COMPUTE_TYPE = "int8"
DEFAULT_FONT_NAME = "DejaVu Sans"
DEFAULT_FONT_SIZE = 74
DEFAULT_MAX_WORDS = 4
DEFAULT_MAX_CHUNK_GAP_SEC = 0.45

# ASS colors use &HAABBGGRR (alpha, blue, green, red).
# Bright yellow #FFE600 -> BGR 00E6FF -> &H0000E6FF&
ASS_WHITE = "&H00FFFFFF&"
ASS_YELLOW = "&H0000E6FF&"
ASS_OUTLINE_BLACK = "&H00000000"
ASS_SHADOW_DARK = "&H80000000"


@dataclass(frozen=True)
class WordTiming:
    word: str
    start: float
    end: float


def format_ass_timestamp(seconds: float) -> str:
    """Format seconds into ASS H:MM:SS.cc timestamp (centiseconds)."""
    clamped = max(0.0, float(seconds))
    total_cs = int(round(clamped * 100.0))
    hours, rem = divmod(total_cs, 360000)
    minutes, rem = divmod(rem, 6000)
    secs, cs = divmod(rem, 100)
    return f"{hours}:{minutes:02d}:{secs:02d}.{cs:02d}"


ORPHEUS_EMOTION_TAG_PATTERN = re.compile(
    r"<\s*(?:chuckle|sigh|gasp|laugh|groan)\s*>",
    flags=re.IGNORECASE,
)


def strip_emotion_tags(text: str) -> str:
    """Remove inline Orpheus emotion tags (<chuckle>, <sigh>, <gasp>, <laugh>, <groan>) cleanly."""
    cleaned = ORPHEUS_EMOTION_TAG_PATTERN.sub(" ", str(text or ""))
    cleaned = re.sub(r"\s+", " ", cleaned)
    return re.sub(r"\s+([,.!?;:])", r"\1", cleaned).strip()


def escape_ass_text(text: str) -> str:
    """Strip emotion tags and escape ASS override control characters so captions never corrupt styling."""
    text = strip_emotion_tags(text)
    return (
        text.replace("\\", r"\\")
        .replace("{", r"\{")
        .replace("}", r"\}")
        .replace("\r", " ")
        .replace("\n", " ")
    )


def escape_ffmpeg_ass_path(path: Path) -> str:
    """Escape a filesystem path for FFmpeg's -vf \"ass=...\" filter argument."""
    posix = path.resolve().as_posix()
    for ch in ("\\", ":", "'", "[", "]", ",", ";"):
        posix = posix.replace(ch, f"\\{ch}")
    return posix


def _clean_word_token(raw: str) -> str:
    cleaned = strip_emotion_tags(raw)
    return re.sub(r"\s+", " ", cleaned.strip())


def group_words_into_chunks(
    words: list[WordTiming],
    *,
    min_words: int = 3,
    max_words: int = DEFAULT_MAX_WORDS,
    max_gap_sec: float = DEFAULT_MAX_CHUNK_GAP_SEC,
) -> list[list[WordTiming]]:
    """Group word timestamps into snappy 3-5 word chunks (breaking on pauses & sentence ends)."""
    max_w = max(1, min(5, int(max_words)))
    cleaned: list[WordTiming] = []
    for item in words:
        tok = _clean_word_token(item.word)
        if not tok:
            continue
        start = max(0.0, float(item.start))
        end = max(start + 0.04, float(item.end))
        if cleaned and start < cleaned[-1].start:
            start = cleaned[-1].end
            end = max(start + 0.04, end)
        cleaned.append(WordTiming(word=tok, start=start, end=end))

    if not cleaned:
        return []

    chunks: list[list[WordTiming]] = []
    current: list[WordTiming] = []
    for idx, wt in enumerate(cleaned):
        if current:
            gap = wt.start - current[-1].end
            prev_ended_sentence = current[-1].word.endswith((".", "!", "?"))
            if len(current) >= max_w or gap > max_gap_sec or prev_ended_sentence:
                chunks.append(current)
                current = []
        current.append(wt)
        # Avoid leaving a tiny orphan word when at least min_words are already buffered.
        if len(current) >= max_w and idx < len(cleaned) - 1:
            chunks.append(current)
            current = []

    if current:
        # Merge a single trailing orphan word if previous chunk stays <= 5 words and close in time.
        if (
            len(current) == 1
            and chunks
            and len(chunks[-1]) < 5
            and (current[0].start - chunks[-1][-1].end) <= max_gap_sec
            and not chunks[-1][-1].word.endswith((".", "!", "?"))
        ):
            chunks[-1].extend(current)
        else:
            chunks.append(current)

    return chunks


def build_ass_document(
    words: list[WordTiming],
    *,
    play_res_x: int = 1920,
    play_res_y: int = 1080,
    font_name: str = DEFAULT_FONT_NAME,
    font_size: int = DEFAULT_FONT_SIZE,
    max_words: int = DEFAULT_MAX_WORDS,
    uppercase: bool = True,
    margin_v: int = 88,
    outline: int = 6,
    shadow: int = 3,
) -> str:
    """Build a styled ASS subtitle document with active-word bright yellow (#FFE600) highlight."""
    header = (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        f"PlayResX: {play_res_x}\n"
        f"PlayResY: {play_res_y}\n"
        "WrapStyle: 2\n"
        "ScaledBorderAndShadow: yes\n"
        "\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, "
        "Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Default,{font_name},{font_size},&H00FFFFFF,{ASS_YELLOW.rstrip('&')},{ASS_OUTLINE_BLACK},"
        f"{ASS_SHADOW_DARK},-1,0,0,0,100,100,0,0,1,{outline},{shadow},2,80,80,{margin_v},1\n"
        "\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )

    chunks = group_words_into_chunks(words, max_words=max_words)
    events: list[str] = []

    for chunk in chunks:
        chunk_tokens = [
            escape_ass_text(w.word.upper() if uppercase else w.word)
            for w in chunk
        ]
        for active_idx, active_word in enumerate(chunk):
            ev_start = active_word.start
            if active_idx < len(chunk) - 1:
                ev_end = max(ev_start + 0.04, chunk[active_idx + 1].start)
            else:
                ev_end = max(ev_start + 0.08, active_word.end)

            styled_parts: list[str] = []
            for j, tok in enumerate(chunk_tokens):
                if j == active_idx:
                    styled_parts.append(f"{{\\c{ASS_YELLOW}}}{tok}{{\\c{ASS_WHITE}}}")
                else:
                    styled_parts.append(tok)
            line_text = " ".join(styled_parts)
            events.append(
                f"Dialogue: 0,{format_ass_timestamp(ev_start)},{format_ass_timestamp(ev_end)},"
                f"Default,,0,0,0,,{line_text}"
            )

    return header + "\n".join(events) + ("\n" if events else "")


def transcribe_word_timestamps(
    audio_path: Path,
    *,
    model_name: str = DEFAULT_WHISPER_MODEL,
    compute_type: str = DEFAULT_COMPUTE_TYPE,
    device: str = "cpu",
    whisper_model: Any = None,
) -> list[WordTiming]:
    """Run faster-whisper with word_timestamps=True on the audio file."""
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found for caption transcription: {audio_path}")

    model = whisper_model
    if model is None:
        from faster_whisper import WhisperModel  # type: ignore[import-not-found]

        print(
            f"Loading faster-whisper model '{model_name}' (device={device}, compute_type={compute_type})...",
            flush=True,
        )
        model = WhisperModel(model_name, device=device, compute_type=compute_type)

    print(f"Transcribing word-level timestamps from {audio_path.name}...", flush=True)
    try:
        segments, _info = model.transcribe(
            str(audio_path),
            language="en",
            word_timestamps=True,
            vad_filter=True,
        )
    except TypeError:
        segments, _info = model.transcribe(
            str(audio_path),
            language="en",
            word_timestamps=True,
        )

    words: list[WordTiming] = []
    for seg in segments:
        seg_words = getattr(seg, "words", None) or []
        if seg_words:
            for w in seg_words:
                tok = _clean_word_token(str(getattr(w, "word", "")))
                if not tok:
                    continue
                words.append(
                    WordTiming(
                        word=tok,
                        start=float(getattr(w, "start", 0.0)),
                        end=float(getattr(w, "end", 0.0)),
                    )
                )
        else:
            # Fallback: evenly distribute segment text across segment span if a segment lacks word timings.
            raw_text = _clean_word_token(str(getattr(seg, "text", "")))
            tokens = raw_text.split()
            if tokens:
                s0 = float(getattr(seg, "start", 0.0))
                s1 = max(s0 + 0.1 * len(tokens), float(getattr(seg, "end", s0)))
                step = (s1 - s0) / float(len(tokens))
                for idx, tok in enumerate(tokens):
                    words.append(WordTiming(word=tok, start=s0 + idx * step, end=s0 + (idx + 1) * step))

    print(f"Extracted {len(words)} word timestamps from {audio_path.name}", flush=True)
    return words


def resolve_master_audio(project_dir: Path) -> Path:
    for candidate in (project_dir / "master_audio.wav", project_dir / "audio" / "master.wav"):
        if candidate.exists() and candidate.stat().st_size > 0:
            return candidate
    raise FileNotFoundError(
        f"No master audio file found in {project_dir} (checked master_audio.wav and audio/master.wav)."
    )


def generate_ass_captions(
    audio_path: Path,
    out_ass_path: Path,
    *,
    model_name: str = DEFAULT_WHISPER_MODEL,
    compute_type: str = DEFAULT_COMPUTE_TYPE,
    font_name: str = DEFAULT_FONT_NAME,
    font_size: int = DEFAULT_FONT_SIZE,
    max_words: int = DEFAULT_MAX_WORDS,
    whisper_model: Any = None,
) -> Path:
    """Transcribe audio with faster-whisper and write a styled word-highlighted .ass file."""
    words = transcribe_word_timestamps(
        audio_path,
        model_name=model_name,
        compute_type=compute_type,
        whisper_model=whisper_model,
    )
    ass_text = build_ass_document(
        words,
        font_name=font_name,
        font_size=font_size,
        max_words=max_words,
    )
    out_ass_path.parent.mkdir(parents=True, exist_ok=True)
    out_ass_path.write_text(ass_text, encoding="utf-8")
    print(f"Wrote word-level ASS captions: {out_ass_path} ({len(words)} words)", flush=True)
    return out_ass_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate word-level yellow-highlighted ASS captions using faster-whisper."
    )
    parser.add_argument("--slug", required=True, help="Project slug inside projects/<slug>/")
    parser.add_argument("--audio", type=Path, default=None, help="Override input WAV/MP3 audio path")
    parser.add_argument("--out", type=Path, default=None, help="Override output .ass path")
    parser.add_argument("--model", default=DEFAULT_WHISPER_MODEL, help=f"faster-whisper model (default: {DEFAULT_WHISPER_MODEL})")
    parser.add_argument("--compute-type", default=DEFAULT_COMPUTE_TYPE, help=f"CTranslate2 compute type (default: {DEFAULT_COMPUTE_TYPE})")
    parser.add_argument("--font-name", default=DEFAULT_FONT_NAME)
    parser.add_argument("--font-size", type=int, default=DEFAULT_FONT_SIZE)
    parser.add_argument("--max-words", type=int, default=DEFAULT_MAX_WORDS)
    args = parser.parse_args()

    project_dir = BASE_DIR / "projects" / args.slug
    audio_path = args.audio or resolve_master_audio(project_dir)
    out_path = args.out or (DEFAULT_OUTPUT_DIR / f"{args.slug}_captions.ass")
    generate_ass_captions(
        audio_path,
        out_path,
        model_name=args.model,
        compute_type=args.compute_type,
        font_name=args.font_name,
        font_size=args.font_size,
        max_words=args.max_words,
    )


if __name__ == "__main__":
    main()
