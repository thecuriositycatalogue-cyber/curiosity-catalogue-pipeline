#!/usr/bin/env python3
"""CPU-only Kaggle helper to build a lean (<5 GB) private persistent cache dataset.

Creates `/kaggle/working/dataset_out/` containing:
  - `wheels/`: pinned offline wheels downloaded with `--no-deps` (~0.25 GB)
  - `hf_home/`: `h94/IP-Adapter` (SDXL ViT-H only) + `hubertsiuzdak/snac_24khz`
  - `dataset-metadata.json`: private Kaggle dataset metadata (`shivendradudhepatil/curiosity-pipeline-cache`)
  - `cache_manifest.json`: versions, sizes, and build timestamp

Uses `HF_HUB_DISABLE_XET=1` and `/tmp` for temp download/reconstruction files so
Kaggle's ~20 GB `/kaggle/working/` quota is never exhausted.
"""

from __future__ import annotations

import datetime as dt
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

# Disable Xet reconstruction spikes and route temp/pip caches to /tmp.
os.environ["HF_HUB_DISABLE_XET"] = "1"
TMP_HF_DIR = Path("/tmp/hf_tmp")
TMP_PIP_DIR = Path("/tmp/pip_tmp")
TMP_HF_DIR.mkdir(parents=True, exist_ok=True)
TMP_PIP_DIR.mkdir(parents=True, exist_ok=True)
os.environ["TMPDIR"] = str(TMP_HF_DIR)
os.environ["PIP_CACHE_DIR"] = str(TMP_PIP_DIR)

OUT_ROOT = Path(os.environ.get("CACHE_OUT_DIR", "/kaggle/working/dataset_out"))
WHEELS_DIR = OUT_ROOT / "wheels"
HF_HOME_DIR = OUT_ROOT / "hf_home"

DATASET_ID = os.environ.get("CACHE_DATASET_ID", "shivendradudhepatil/curiosity-pipeline-cache")
DATASET_TITLE = os.environ.get("CACHE_DATASET_TITLE", "Curiosity Pipeline Cache")

PINNED_WHEELS: tuple[str, ...] = (
    "vllm==0.35.0",
    "orpheus-speech",
    "snac==1.2.1",
    "bitsandbytes==0.51.0",
    "einops==0.8.2",
    "huggingface_hub==2.8.0",
    "packaging==26.3",
)

HF_MODELS: tuple[tuple[str, list[str] | None], ...] = (
    (
        "h94/IP-Adapter",
        [
            "sdxl_models/ip-adapter-plus_sdxl_vit-h.safetensors",
            "sdxl_models/image_encoder/config.json",
            "sdxl_models/image_encoder/model.safetensors",
        ],
    ),
    ("hubertsiuzdak/snac_24khz", None),
)


def log_disk(label: str) -> None:
    parts = [f"[DISK] {label}:"]
    for mount in ("/kaggle/working", "/tmp"):
        p = Path(mount)
        if p.exists():
            u = shutil.disk_usage(p)
            parts.append(f"{mount} free={u.free / (1024**3):.2f}GB/{u.total / (1024**3):.2f}GB")
    print(" | ".join(parts), flush=True)


def resolve_hf_token() -> str:
    for env_name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        val = str(os.environ.get(env_name) or "").strip()
        if val:
            return val
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore[import-not-found]

        val = str(UserSecretsClient().get_secret("HF_TOKEN") or "").strip()
        if val:
            return val
    except Exception:
        pass
    return ""


def download_wheels() -> list[str]:
    log_disk("before wheels")
    WHEELS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {len(PINNED_WHEELS)} wheels (--no-deps) to {WHEELS_DIR}...")
    cmd = [
        sys.executable,
        "-m",
        "pip",
        "download",
        "--no-deps",
        "--no-cache-dir",
        "--dest",
        str(WHEELS_DIR),
        *PINNED_WHEELS,
    ]
    subprocess.run(cmd, check=True)
    files = sorted(p.name for p in WHEELS_DIR.glob("*.whl"))
    print(f"Downloaded {len(files)} wheel file(s): {files}")
    log_disk("after wheels")
    return files


def ensure_hf_hub_ready() -> None:
    try:
        from huggingface_hub import snapshot_download  # noqa: F401
        return
    except ModuleNotFoundError:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "-U", "--no-cache-dir", "huggingface_hub==2.8.0"],
            check=True,
        )


def download_hf_models(hf_token: str) -> list[dict[str, object]]:
    ensure_hf_hub_ready()
    HF_HOME_DIR.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(TMP_HF_DIR / "hf_home")
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(HF_HOME_DIR / "hub")
    if hf_token:
        os.environ["HF_TOKEN"] = hf_token
        os.environ["HUGGING_FACE_HUB_TOKEN"] = hf_token
        print("HF_TOKEN configured (value not logged).")

    from huggingface_hub import snapshot_download  # type: ignore[import-not-found]

    summary: list[dict[str, object]] = []
    for repo_id, allow_patterns in HF_MODELS:
        log_disk(f"before {repo_id}")
        print(f"Downloading HF snapshot: {repo_id} -> {HF_HOME_DIR}/hub (HF_HUB_DISABLE_XET=1)...")
        kwargs: dict[str, object] = {
            "repo_id": repo_id,
            "cache_dir": str(HF_HOME_DIR / "hub"),
            "token": hf_token or None,
        }
        if allow_patterns:
            kwargs["allow_patterns"] = allow_patterns
        try:
            local_path = snapshot_download(**kwargs)
            summary.append({"repo_id": repo_id, "local_path": str(local_path), "status": "ok"})
            print(f"  OK: {repo_id}")
        except Exception as exc:
            msg = f"{type(exc).__name__}: {exc}"
            print(f"  WARN: failed to download {repo_id}: {msg}", file=sys.stderr)
            summary.append({"repo_id": repo_id, "status": "error", "error": msg[:240]})
        log_disk(f"after {repo_id}")
    return summary


def dir_size_gb(path: Path) -> float:
    total = 0
    for p in path.rglob("*"):
        if p.is_file() and not p.is_symlink():
            total += p.stat().st_size
    return round(total / (1024**3), 2)


def write_metadata_and_manifest(wheels: list[str], models: list[dict[str, object]]) -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    meta = {
        "title": DATASET_TITLE,
        "id": DATASET_ID,
        "licenses": [{"name": "CC0-1.0"}],
        "isPrivate": True,
    }
    (OUT_ROOT / "dataset-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    manifest = {
        "built_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "dataset_id": DATASET_ID,
        "hf_hub_disable_xet": True,
        "pinned_wheels": list(PINNED_WHEELS),
        "wheel_files": wheels,
        "models": models,
        "hf_home_gb": dir_size_gb(HF_HOME_DIR),
        "wheels_gb": dir_size_gb(WHEELS_DIR),
        "total_gb": dir_size_gb(OUT_ROOT),
    }
    (OUT_ROOT / "cache_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("Cache build complete:")
    print(json.dumps(manifest, indent=2))
    print(f"TOTAL {OUT_ROOT} SIZE: {manifest['total_gb']:.2f} GB (wheels={manifest['wheels_gb']:.2f} GB, hf_home={manifest['hf_home_gb']:.2f} GB)")
    log_disk("final")


def main() -> int:
    log_disk("start")
    hf_token = resolve_hf_token()
    wheels = download_wheels()
    models = download_hf_models(hf_token)
    write_metadata_and_manifest(wheels, models)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
