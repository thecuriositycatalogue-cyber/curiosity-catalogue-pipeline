"""Zero-queue Modal CPU backup render worker ($30/mo free credits, persistent HF cache)."""
from __future__ import annotations

import os
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

import modal

app = modal.App("curiosity-cpu-render")
hf_vol = modal.Volume.from_name("curiosity-hf-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg", "fonts-dejavu-core", "fonts-liberation")
    .pip_install("torch", "torchaudio", extra_index_url="https://download.pytorch.org/whl/cpu")
    .pip_install("playwright", "numpy")
    .run_commands("python -m playwright install --with-deps chromium")
    .pip_install("chatterbox-tts", extra_options="--no-deps")
    .pip_install(
        "conformer", "s3tokenizer", "resemble-perth", "pyloudnorm", "omegaconf",
        "antlr4-python3-runtime==4.9.3", "onnx", "onnxruntime", "diffusers",
        "safetensors", "einops", "librosa", "soundfile", "transformers",
    )
    .add_local_file("kaggle_worker/worker.py", "/app/worker.py")
)


@app.function(
    image=image,
    cpu=4.0,
    memory=8192,
    timeout=3600,
    volumes={"/cache/hf": hf_vol},
)
def render_job(job_tar_bytes: bytes, hf_token: str = "", ntfy_topic: str = "") -> bytes:
    work = Path(tempfile.mkdtemp(prefix="modal_job_"))
    inp = work / "in"
    out = work / "out"
    inp.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)

    tar_in = work / "in.tar.gz"
    tar_in.write_bytes(job_tar_bytes)
    with tarfile.open(tar_in, "r:gz") as tf:
        tf.extractall(inp)

    env = dict(os.environ)
    env["HF_HOME"] = "/cache/hf"
    env["HF_HUB_CACHE"] = "/cache/hf/hub"
    env["SKIP_ENSURE_DEPS"] = "1"
    env["SKIP_GH_CALLBACK"] = "1"
    if hf_token:
        env["HF_TOKEN"] = hf_token
    if ntfy_topic:
        env["NTFY_TOPIC"] = ntfy_topic

    subprocess.run(
        ["python", "/app/worker.py", "--input-dir", str(inp), "--output-dir", str(out)],
        env=env,
        check=True,
    )
    hf_vol.commit()

    tar_out = work / "out.tar.gz"
    with tarfile.open(tar_out, "w:gz") as tf:
        for name in ("final_1080p.mp4", "captions.ass", "orpheus_line_timings.json"):
            p = out / name
            if p.is_file():
                tf.add(p, arcname=name)
    data = tar_out.read_bytes()
    shutil.rmtree(work, ignore_errors=True)
    return data


@app.local_entrypoint()
def main(input_dir: str = ".kaggle_job", output_dir: str = "output_modal"):
    inp = Path(input_dir)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    with tempfile.NamedTemporaryFile(suffix=".tar.gz", delete=False) as tmp:
        tar_path = Path(tmp.name)
    with tarfile.open(tar_path, "w:gz") as tf:
        for p in inp.rglob("*"):
            if p.is_file():
                tf.add(p, arcname=p.relative_to(inp))

    out_bytes = render_job.remote(
        tar_path.read_bytes(),
        hf_token=os.environ.get("HF_TOKEN", ""),
        ntfy_topic=os.environ.get("NTFY_TOPIC", ""),
    )
    tar_path.unlink(missing_ok=True)

    out_tar = out / "modal_out.tar.gz"
    out_tar.write_bytes(out_bytes)
    with tarfile.open(out_tar, "r:gz") as tf:
        tf.extractall(out)
    out_tar.unlink(missing_ok=True)
    print(f"Modal CPU render complete -> {out}")
