#!/usr/bin/env bash
set -euo pipefail

# Lightweight container bootstrap for Python 3.11 + ffmpeg + libcairo2 + resvg + .venv
sudo apt-get update
sudo apt-get install -y --no-install-recommends \
  ffmpeg \
  libcairo2 \
  libpango-1.0-0 \
  libpangocairo-1.0-0 \
  libgdk-pixbuf-2.0-0 \
  fonts-dejavu-core \
  curl \
  ca-certificates

if ! command -v resvg >/dev/null 2>&1; then
  TMP_RESVG="$(mktemp -d)"
  if curl -fsSL "https://github.com/RazrFalcon/resvg/releases/latest/download/resvg-linux-x86_64.tar.gz" -o "${TMP_RESVG}/resvg.tar.gz"; then
    tar -xzf "${TMP_RESVG}/resvg.tar.gz" -C "${TMP_RESVG}"
    if [ -f "${TMP_RESVG}/resvg" ]; then
      sudo install -m 0755 "${TMP_RESVG}/resvg" /usr/local/bin/resvg
    fi
  else
    echo "Warning: resvg binary download skipped; CairoSVG remains available." >&2
  fi
  rm -rf "${TMP_RESVG}"
fi

python3 -m venv .venv
.venv/bin/pip install --no-cache-dir --upgrade pip
.venv/bin/pip install --no-cache-dir -r requirements.txt
.venv/bin/pip install --no-cache-dir kokoro-onnx soundfile "misaki[en]" edge-tts

# Pre-cache Kokoro-ONNX neural TTS weights into assets/models/kokoro/
KOKORO_DIR="assets/models/kokoro"
mkdir -p "${KOKORO_DIR}"
if [ ! -f "${KOKORO_DIR}/kokoro-v1.0.onnx" ]; then
  curl -fsSL "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx" -o "${KOKORO_DIR}/kokoro-v1.0.onnx" \
    || curl -fsSL "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/kokoro-v1.0.onnx" -o "${KOKORO_DIR}/kokoro-v1.0.onnx"
fi
if [ ! -f "${KOKORO_DIR}/voices-v1.0.bin" ]; then
  curl -fsSL "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin" -o "${KOKORO_DIR}/voices-v1.0.bin" \
    || curl -fsSL "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/voices-v1.0.bin" -o "${KOKORO_DIR}/voices-v1.0.bin"
fi

echo "Devcontainer setup complete (ffmpeg + libcairo2 + resvg + Kokoro neural TTS + .venv)."
