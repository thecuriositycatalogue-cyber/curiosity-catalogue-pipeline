import json, os, pathlib, subprocess, sys, requests

REPO = "thecuriositycatalogue-cyber/curiosity-catalogue-pipeline"
BRANCH = "main"

def get_secret(name: str, default: str = "") -> str:
    val = os.environ.get(name, "")
    if not val:
        try:
            from kaggle_secrets import UserSecretsClient
            val = UserSecretsClient().get_secret(name) or ""
        except Exception:
            pass
    return val or default

def notify(topic: str, title: str, msg: str):
    if not topic:
        return
    try:
        requests.post(
            f"https://ntfy.sh/{topic}",
            data=msg.encode("utf-8"),
            headers={"Title": title},
            timeout=10,
        )
    except Exception as e:
        print(f"ntfy error: {e}")

def main():
    gh_token = get_secret("GH_DISPATCH_TOKEN")
    hf_token = get_secret("HF_TOKEN")
    ntfy_topic = get_secret("NTFY_TOPIC", "curiosity-cat-9f3a2k")
    slug = os.environ.get("VIDEO_SLUG", "why-you-cringe-at-old-memories")
    max_scenes = os.environ.get("MAX_SCENES", "")

    if hf_token:
        os.environ["HF_TOKEN"] = hf_token

    work_dir = pathlib.Path("/kaggle/working/job")
    proj_dir = work_dir / "project"
    proj_dir.mkdir(parents=True, exist_ok=True)

    headers = {"Authorization": f"token {gh_token}"} if gh_token else {}
    for fname in ("scenes_prompts.json", "script.json"):
        url = f"https://raw.githubusercontent.com/{REPO}/{BRANCH}/projects/{slug}/{fname}"
        r = requests.get(url, headers=headers, timeout=30)
        r.raise_for_status()
        (proj_dir / fname).write_text(r.text, encoding="utf-8")

    scenes_out = work_dir / "scenes.json"
    cmd_prep = [sys.executable, "prepare_scenes.py", str(proj_dir), str(scenes_out)]
    if max_scenes:
        cmd_prep.append(str(max_scenes))
    subprocess.run(cmd_prep, check=True)

    os.environ.setdefault("HF_HOME", "/tmp/hf_cache")
    os.environ.setdefault("VLLM_CACHE_ROOT", "/tmp/vllm_cache")

    subprocess.run([sys.executable, "worker.py", "--input-dir", str(work_dir)], check=True)

    mp4_path = work_dir / "final_1080p.mp4"
    if not mp4_path.exists():
        matches = list(pathlib.Path("/kaggle/working").rglob("final_1080p.mp4"))
        if not matches:
            raise FileNotFoundError("final_1080p.mp4 not found after render")
        mp4_path = matches[0]

    tag = f"render-{slug}"
    api_headers = {
        "Authorization": f"Bearer {gh_token}",
        "Accept": "application/vnd.github+json",
    }
    rel_url = f"https://api.github.com/repos/{REPO}/releases/tags/{tag}"
    rel = requests.get(rel_url, headers=api_headers, timeout=30)
    if rel.status_code == 404:
        rel = requests.post(
            f"https://api.github.com/repos/{REPO}/releases",
            headers=api_headers,
            json={"tag_name": tag, "name": f"Render {slug}"},
            timeout=30,
        )
    rel.raise_for_status()
    upload_url = rel.json()["upload_url"].split("{")[0] + f"?name=final_1080p.mp4"

    with mp4_path.open("rb") as f:
        up = requests.post(
            upload_url,
            headers={**api_headers, "Content-Type": "video/mp4"},
            data=f,
            timeout=300,
        )
    up.raise_for_status()
    asset_url = up.json()["browser_download_url"]

    disp = requests.post(
        f"https://api.github.com/repos/{REPO}/dispatches",
        headers=api_headers,
        json={
            "event_type": "kaggle_render_complete",
            "client_payload": {
                "source": "kaggle",
                "slug": slug,
                "max_scenes": max_scenes or None,
                "asset_url": asset_url,
            },
        },
        timeout=30,
    )
    print(f"Dispatch status: {disp.status_code}")
    notify(ntfy_topic, "Kaggle Render Complete", f"Kaggle finished {slug}; triggered finish_upload.yml.")

if __name__ == "__main__":
    main()
