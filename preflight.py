import ast, json, pathlib, re, subprocess, sys

ROOT = pathlib.Path(".")
errors = []
warnings = []

print("=== 1. PYTHON SYNTAX & STATIC SCAN ===")
py_files = list(ROOT.rglob("*.py"))
for f in py_files:
    if any(p in f.parts for p in (".git", "__pycache__", ".venv", "venv")):
        continue
    try:
        src = f.read_text(encoding="utf-8", errors="replace")
        ast.parse(src, filename=str(f))
        print(f"  [OK] {f}")
    except SyntaxError as e:
        errors.append(f"SyntaxError in {f}:{e.lineno}: {e.msg}")

print("\n=== 2. NOTEBOOK SCAN (colab_render.ipynb) ===")
for nb_path in ROOT.rglob("colab_render.ipynb"):
    try:
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        for idx, cell in enumerate(nb.get("cells", [])):
            if cell.get("cell_type") != "code":
                continue
            code = "".join(cell.get("source", []))
            if "git commit" in code or "git push" in code:
                warnings.append(f"{nb_path} cell #{idx}: leftover git commit/push cell found (remove before Run all)")
            if re.search(r"MAX_SCENES\s*=\s*2\b", code):
                warnings.append(f"{nb_path} cell #{idx}: hardcoded MAX_SCENES = 2 found")
            if re.search(r"pip install.*-U.*torch", code):
                warnings.append(f"{nb_path} cell #{idx}: 'pip install -U torch' can trigger torch/vllm ABI mismatch (torch._opaque_base)")
            try:
                ast.parse("\n".join(l for l in code.splitlines() if not l.lstrip().startswith(("!", "%"))))
            except SyntaxError as e:
                errors.append(f"{nb_path} cell #{idx} SyntaxError: {e.msg} (line {e.lineno})")
        print(f"  [OK] Parsed {nb_path} ({len(nb.get('cells', []))} cells)")
    except Exception as e:
        errors.append(f"Failed to parse {nb_path}: {e}")

print("\n=== 3. WORKER.PY CACHE & DEPENDENCY CHECK ===")
worker = ROOT / "kaggle_worker" / "worker.py"
if worker.exists():
    wsrc = worker.read_text(encoding="utf-8", errors="replace")
    if "/tmp/hf_cache" in wsrc:
        warnings.append(f"{worker}: contains /tmp/hf_cache fallback (may lose cached weights on Colab restart)")
    if "os.environ[\"HF_HOME\"]" in wsrc or "os.environ['HF_HOME']" in wsrc:
        warnings.append(f"{worker}: directly overwrites HF_HOME (use os.environ.setdefault to respect Drive cache)")
    print(f"  [OK] Scanned {worker}")
else:
    warnings.append(f"{worker} not found")

print("\n=== 4. PIP DRY-RUN CHECK (no GPU, no big downloads) ===")
cmd = [sys.executable, "-m", "pip", "install", "--dry-run", "--break-system-packages", "-q",
       "diffusers", "transformers", "accelerate", "soundfile", "jinja2", "huggingface_hub"]
res = subprocess.run(cmd, capture_output=True, text=True)
if res.returncode != 0:
    warnings.append(f"pip dry-run reported issues:\n{res.stderr.strip()[:400]}")
else:
    print("  [OK] Core Python deps resolve cleanly (dry-run)")

print("\n=== 5. RUFF LINT CHECK (optional) ===")
if subprocess.run(["which", "ruff"], capture_output=True).returncode == 0:
    r = subprocess.run(["ruff", "check", "--select=E9,F63,F7,F82", "."], capture_output=True, text=True)
    if r.returncode != 0:
        errors.append(f"Ruff fatal issues:\n{r.stdout.strip()[:600]}")
    else:
        print("  [OK] Ruff passed fatal syntax/undefined-name checks")
else:
    print("  [SKIP] ruff not installed (run: pip install ruff)")

print("\n================ SUMMARY ================")
for w in warnings:
    print(f"  [WARN] {w}")
for e in errors:
    print(f"  [FAIL] {e}")
if errors:
    print(f"\nPREFLIGHT FAILED ({len(errors)} error(s), {len(warnings)} warning(s))")
    sys.exit(1)
print(f"\nPREFLIGHT PASSED ({len(warnings)} warning(s))")
