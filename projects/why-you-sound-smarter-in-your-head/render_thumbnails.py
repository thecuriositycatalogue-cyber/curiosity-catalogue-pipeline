#!/usr/bin/env python3
"""Render 3 hand-drawn 1280x720 A/B thumbnails for 'why-you-sound-smarter-in-your-head'."""

from __future__ import annotations

import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(BASE_DIR / "scripts"))

from thumbnail_builder import render_thumbnails_for_slug  # noqa: E402


def main() -> None:
    render_thumbnails_for_slug("why-you-sound-smarter-in-your-head", base_dir=BASE_DIR)


if __name__ == "__main__":
    main()
