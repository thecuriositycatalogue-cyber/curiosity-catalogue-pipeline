#!/usr/bin/env python3
"""Delegate '5-pm-brain-freeze' audio synthesis to the shared scripts/build_audio.py."""

import subprocess
import sys
from pathlib import Path

BASE_DIR = Path.home() / "youtube-channel"

if __name__ == "__main__":
    cmd = [sys.executable, str(BASE_DIR / "scripts/build_audio.py"), "--slug", "5-pm-brain-freeze", *sys.argv[1:]]
    raise SystemExit(subprocess.call(cmd))
