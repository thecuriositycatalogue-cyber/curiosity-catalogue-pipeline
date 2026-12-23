# Curiosity Pipeline Cache Builder (CPU-only)

One-time helper to bundle offline Python wheels and Hugging Face model weights into a **single private Kaggle Dataset** (`shivendradudhepatil/curiosity-pipeline-cache`) so GPU render workers skip PyPI/HF cold-starts.

## What gets bundled under `/kaggle/working/dataset_out/`
- `wheels/` (`--no-deps`, leaving Kaggle's system `torch` intact):
  - `vllm==0.35.0`
  - `orpheus-speech`
  - `snac==1.2.1`
  - `bitsandbytes==0.51.0`
  - `einops==0.8.2`
  - `huggingface_hub==2.8.0`
  - `packaging==26.3`
- `hf_home/` (`HF_HOME=/kaggle/working/dataset_out/hf_home`):
  - `canopylabs/orpheus-3b-0.1-ft`
  - `stabilityai/sdxl-turbo` (fp16)
  - `stabilityai/stable-video-diffusion-img2vid-xt` (fp16)
  - `hubertsiuzdak/snac_24khz`
- `dataset-metadata.json` (`isPrivate: true`) and `cache_manifest.json`

## How to run once on Kaggle (CPU-only)
1. Push the CPU-only script (or paste `build_cache.py` into a new **CPU**, **Internet ON**, **Private** Kaggle notebook):
   ```bash
   kaggle kernels push -p kaggle_cache_builder
   ```
2. In the Kaggle notebook **Add-ons → Secrets**, add `HF_TOKEN` (must have accepted the license for `canopylabs/orpheus-3b-0.1-ft`) and attach it to the notebook.
3. Run the notebook once on **CPU** (no GPU quota consumed).
4. From the finished kernel's **Output** tab, click **New Dataset**, name it `curiosity-pipeline-cache`, keep visibility **Private**, and save — **or** create it from the saved output folder:
   ```bash
   kaggle datasets create -p /kaggle/working/dataset_out --dir-mode zip
   ```
5. Once live, attach `shivendradudhepatil/curiosity-pipeline-cache` to `kaggle_worker/kernel-metadata.json` and point `HF_HOME` at `/kaggle/input/curiosity-pipeline-cache/hf_home` and offline wheels at `/kaggle/input/curiosity-pipeline-cache/wheels`.
