import json, pathlib, sys

def prepare(project_dir: str, out_path: str, max_scenes: int | None = None):
    p = pathlib.Path(project_dir)
    prompts_data = json.loads((p / "scenes_prompts.json").read_text(encoding="utf-8"))
    script_data = json.loads((p / "script.json").read_text(encoding="utf-8"))

    beat_to_text = {}
    for sent in script_data.get("sentences", []):
        txt = sent.get("text", "").strip()
        for bid in sent.get("beat_ids", []):
            beat_to_text[bid] = txt

    merged = []
    for sc in prompts_data.get("scenes", []):
        sc_copy = dict(sc)
        narration = beat_to_text.get(sc.get("beat_id"), "")
        sc_copy["narration_text"] = narration
        sc_copy["text"] = narration
        merged.append(sc_copy)

    if max_scenes:
        merged = merged[:max_scenes]

    out_data = dict(prompts_data)
    out_data["slug"] = p.name
    out_data["scenes"] = merged
    pathlib.Path(out_path).write_text(json.dumps(out_data, indent=2), encoding="utf-8")
    print(f"Prepared {len(merged)} scenes -> {out_path}")

if __name__ == "__main__":
    max_s = int(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3] else None
    prepare(sys.argv[1], sys.argv[2], max_s)
