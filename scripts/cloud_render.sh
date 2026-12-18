#!/usr/bin/env bash
set -euo pipefail

# Offload 1080p render + thumbnail generation + YouTube upload to an 8-core GitHub Codespace
# (auto-falling back to the highest available CPU machine type if 8-core is unavailable),
# run verified post-upload cleanup, show before/after /workspaces disk space, and delete
# the Codespace by default once upload is confirmed (pass --keep-stopped to stop instead).
#
# Usage:
#   bash scripts/cloud_render.sh <slug> [--codespace <name>] [--repo <owner/repo>] [--machine <spec>] [--use-pollinations | --no-pollinations] [--pollinations-seed <seed>] [--delete-after | --keep-stopped] [-- <upload_youtube.py flags>]
# Example:
#   bash scripts/cloud_render.sh 5-pm-brain-freeze --schedule --post-comment
#   bash scripts/cloud_render.sh 5-pm-brain-freeze --no-pollinations --keep-stopped --schedule

if [ $# -lt 1 ]; then
  echo "Usage: $0 <slug> [--codespace <name>] [--repo <owner/repo>] [--machine <spec>] [--use-pollinations | --no-pollinations] [--pollinations-seed <seed>] [--delete-after | --keep-stopped] [-- <upload_youtube.py flags>]" >&2
  exit 1
fi

if ! command -v gh >/dev/null 2>&1; then
  echo "Error: GitHub CLI ('gh') is required for Codespaces offload." >&2
  exit 1
fi

SLUG="$1"
shift

CODESPACE_NAME=""
REPO=""
MACHINE="standardLinux32gb"
USE_POLLINATIONS=true
POLLINATIONS_SEED=""
DELETE_AFTER=true
UPLOAD_VERIFIED=false
UPLOAD_ARGS=()

while [ $# -gt 0 ]; do
  case "$1" in
    --codespace)
      CODESPACE_NAME="${2:-}"
      shift 2
      ;;
    --repo)
      REPO="${2:-}"
      shift 2
      ;;
    --machine)
      MACHINE="${2:-}"
      shift 2
      ;;
    --use-pollinations)
      USE_POLLINATIONS=true
      shift
      ;;
    --no-pollinations)
      USE_POLLINATIONS=false
      shift
      ;;
    --pollinations-seed)
      POLLINATIONS_SEED="${2:-}"
      shift 2
      ;;
    --delete-after)
      DELETE_AFTER=true
      shift
      ;;
    --keep-stopped)
      DELETE_AFTER=false
      shift
      ;;
    --)
      shift
      UPLOAD_ARGS+=("$@")
      break
      ;;
    *)
      UPLOAD_ARGS+=("$1")
      shift
      ;;
  esac
done

LOCAL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOCAL_PROJ="${LOCAL_ROOT}/projects/${SLUG}"
if [ ! -d "${LOCAL_PROJ}" ]; then
  echo "Error: project directory not found at ${LOCAL_PROJ}" >&2
  exit 1
fi

if [ -z "${CODESPACE_NAME}" ]; then
  if [ -z "${REPO}" ]; then
    REPO="$(git -C "${LOCAL_ROOT}" config --get remote.origin.url 2>/dev/null | sed -E 's#(git@github\.com:|https://github\.com/)##; s#\.git$##' || true)"
  fi
  if [ -n "${REPO}" ]; then
    CODESPACE_NAME="$(gh codespace list --repo "${REPO}" --json name --jq '.[0].name' 2>/dev/null || true)"
  fi
  if [ -z "${CODESPACE_NAME}" ]; then
    if [ -z "${REPO}" ]; then
      echo "Error: pass --codespace <name> or --repo <owner/repo> (git remote origin not found)." >&2
      exit 1
    fi
    echo "Creating 8-core Codespace (${MACHINE}) for ${REPO}..."
    if ! CODESPACE_NAME="$(gh codespace create --repo "${REPO}" --machine "${MACHINE}" --idle-timeout 15m 2>/tmp/gh_cs_create.err)"; then
      cat /tmp/gh_cs_create.err >&2 || true
      echo "8-core machine '${MACHINE}' unavailable; probing highest available CPU machine tier..." >&2
      BEST_MACHINE="$(gh api "/repos/${REPO}/codespaces/machines" --jq '[.machines[]] | sort_by(-.cpus, -.memory_in_bytes) | .[0].name' 2>/dev/null || true)"
      for cand in "${BEST_MACHINE}" "basicLinux32gb" "standardLinux"; do
        [ -n "${cand}" ] || continue
        [ "${cand}" != "${MACHINE}" ] || continue
        echo "Retrying Codespace creation with '${cand}'..." >&2
        if CODESPACE_NAME="$(gh codespace create --repo "${REPO}" --machine "${cand}" --idle-timeout 15m 2>/tmp/gh_cs_create.err)"; then
          break
        fi
        CODESPACE_NAME=""
      done
      if [ -z "${CODESPACE_NAME}" ]; then
        echo "Falling back to repository default Codespace machine..." >&2
        CODESPACE_NAME="$(gh codespace create --repo "${REPO}" --idle-timeout 15m)"
      fi
    fi
    rm -f /tmp/gh_cs_create.err
  fi
fi

cleanup_codespace() {
  if [ -n "${CODESPACE_NAME}" ]; then
    if [ "${DELETE_AFTER}" = true ] && [ "${UPLOAD_VERIFIED}" = true ]; then
      echo "Deleting Codespace ${CODESPACE_NAME} after verified upload to prevent idle 32 GB storage burn..."
      gh codespace delete -c "${CODESPACE_NAME}" --force >/dev/null 2>&1 || true
    else
      echo "Stopping Codespace ${CODESPACE_NAME} to preserve free core-hours..."
      gh codespace stop -c "${CODESPACE_NAME}" >/dev/null 2>&1 || true
    fi
  fi
}
trap cleanup_codespace EXIT

echo "Using Codespace: ${CODESPACE_NAME}"
REMOTE_ROOT="$(gh codespace ssh --codespace "${CODESPACE_NAME}" -- 'pwd' | tr -d '\r')"

# Sync project directory (including script.json) and package/captions metadata into the Codespace
HAS_LOCAL_AUDIO=false
if [ -f "${LOCAL_PROJ}/audio/master.wav" ] || [ -f "${LOCAL_PROJ}/master_audio.wav" ]; then
  HAS_LOCAL_AUDIO=true
fi

gh codespace ssh --codespace "${CODESPACE_NAME}" -- "mkdir -p '${REMOTE_ROOT}/projects' '${REMOTE_ROOT}/output'"
gh codespace cp -e -r --codespace "${CODESPACE_NAME}" "${LOCAL_PROJ}" "remote:${REMOTE_ROOT}/projects/"
if [ -f "${LOCAL_PROJ}/script.json" ]; then
  gh codespace cp -e --codespace "${CODESPACE_NAME}" "${LOCAL_PROJ}/script.json" "remote:${REMOTE_ROOT}/projects/${SLUG}/"
fi
for ext in "_package.md" "_captions.srt"; do
  if [ -f "${LOCAL_ROOT}/output/${SLUG}${ext}" ]; then
    gh codespace cp -e --codespace "${CODESPACE_NAME}" "${LOCAL_ROOT}/output/${SLUG}${ext}" "remote:${REMOTE_ROOT}/output/"
  fi
done

# Synthesize Kokoro-ONNX neural TTS (when audio/master.wav is missing locally),
# extract 30 Hz RMS speech envelopes & render 30 fps video, capture before/after disk usage,
# and upload using Codespaces Secrets (YOUTUBE_CLIENT_SECRETS_JSON & YOUTUBE_TOKEN_JSON).
UPLOAD_ESCAPED=""
if [ ${#UPLOAD_ARGS[@]} -gt 0 ]; then
  printf -v UPLOAD_ESCAPED " %q" "${UPLOAD_ARGS[@]}"
fi

POLLINATIONS_SEED_ARG=""
if [ -n "${POLLINATIONS_SEED}" ]; then
  printf -v POLLINATIONS_SEED_ARG " --seed %q" "${POLLINATIONS_SEED}"
fi

gh codespace ssh --codespace "${CODESPACE_NAME}" -- bash -lc "
set -euo pipefail
cd '${REMOTE_ROOT}'
if [ '${HAS_LOCAL_AUDIO}' = false ] && [ ! -f 'projects/${SLUG}/audio/master.wav' ] && [ ! -f 'projects/${SLUG}/master_audio.wav' ]; then
  echo 'Running cloud Kokoro-ONNX multi-voice TTS synthesis...'
  .venv/bin/python scripts/build_audio.py --slug '${SLUG}' --tts-engine kokoro
fi
if [ '${USE_POLLINATIONS}' = true ]; then
  echo 'Generating missing body illustration frames via Pollinations.ai...'
  .venv/bin/python scripts/generate_frames.py --slug '${SLUG}'${POLLINATIONS_SEED_ARG}
fi
if [ -f 'projects/${SLUG}/render_thumbnails.py' ]; then
  .venv/bin/python 'projects/${SLUG}/render_thumbnails.py'
fi
.venv/bin/python scripts/render_video.py --slug '${SLUG}'
echo '=== Disk Space BEFORE Upload ==='
df -h /workspaces 2>/dev/null || df -h '${REMOTE_ROOT}'
.venv/bin/python scripts/upload_youtube.py --slug '${SLUG}' --no-cleanup-after-upload${UPLOAD_ESCAPED}
echo '=== Disk Space AFTER Upload ==='
df -h /workspaces 2>/dev/null || df -h '${REMOTE_ROOT}'
"

# Copy final MP4 video + lightweight preserved deliverables back locally before Codespace teardown
for f in "${SLUG}_final.mp4" "${SLUG}_qa_grid.png" "${SLUG}_package.md" "${SLUG}_captions.srt" "${SLUG}_thumb_A.png" "${SLUG}_thumb_B.png" "${SLUG}_thumb_C.png"; do
  gh codespace cp -e --codespace "${CODESPACE_NAME}" "remote:${REMOTE_ROOT}/output/${f}" "${LOCAL_ROOT}/output/" 2>/dev/null || true
done
if [ -s "${LOCAL_ROOT}/output/${SLUG}_final.mp4" ]; then
  echo "Saved final video locally: ${LOCAL_ROOT}/output/${SLUG}_final.mp4"
  ls -lh "${LOCAL_ROOT}/output/${SLUG}_final.mp4"
else
  echo "Warning: ${LOCAL_ROOT}/output/${SLUG}_final.mp4 was not downloaded from Codespace." >&2
fi

UPLOAD_VERIFIED=true
if [ "${DELETE_AFTER}" = true ]; then
  echo "Upload verified on The Curiosity Catalogue; deleting Codespace ${CODESPACE_NAME}..."
  gh codespace delete -c "${CODESPACE_NAME}" --force
  CODESPACE_NAME=""
  echo "Cloud render, verified YouTube upload, cleanup, and Codespace deletion complete for '${SLUG}'."
else
  echo "Cloud render, verified YouTube upload, cleanup, and Codespace stop complete for '${SLUG}' (--keep-stopped)."
fi
