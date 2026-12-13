#!/usr/bin/env python3
import os, sys, json, time, subprocess
from pathlib import Path

PY = "/tmp/uv-venv/bin/python3"
ROOT = "/data/bgrm"
DATA = "/data/stores"
OUT = "/data/runs_v4"
HF_REPO = "NikitHamal/nepmatte"
os.makedirs(OUT, exist_ok=True)

env = dict(os.environ)
env["PYTHONPATH"] = ROOT
env["HF_TOKEN"] = open("/tmp/hf_token").read().strip()
env["PYTHONUNBUFFERED"] = "1"

jobs = [
    (
        "v4_dinov2_b",
        [
            PY, "-m", "nepmatte.train",
            "--preset", "nepmatte_v4_dinov2_b",
            "--data", DATA,
            "--out", f"{OUT}/nepmatte_v4_dinov2_b",
            "--res", "768x576",
            "--hi-res", "768x576",
            "--hi-frac", "0.50",
            "--batch", "14",
            "--lr", "2.5e-4",
            "--enc-lr-mult", "0.12",
            "--warmup-min", "3.0",
            "--hard-mult", "1.25",
            "--lowcon-dark", "0.65",
            "--teacher", "/data/runs_v3/nepmatte_v3_pro_final/ema.pt",
            "--kd", "0.15",
            "--minutes", "60",
            "--eval-every-min", "18",
            "--ckpt-every-min", "15",
            "--hf-repo", HF_REPO,
            "--no-export",
        ],
    ),
    (
        "v4_dinov2_s",
        [
            PY, "-m", "nepmatte.train",
            "--preset", "nepmatte_v4_dinov2_s",
            "--data", DATA,
            "--out", f"{OUT}/nepmatte_v4_dinov2_s",
            "--res", "768x576",
            "--hi-res", "768x576",
            "--hi-frac", "0.50",
            "--batch", "20",
            "--lr", "3.5e-4",
            "--enc-lr-mult", "0.15",
            "--warmup-min", "3.0",
            "--hard-mult", "1.25",
            "--lowcon-dark", "0.65",
            "--teacher", "/data/runs_v3/nepmatte_v3_pro_final/ema.pt",
            "--kd", "0.25",
            "--minutes", "60",
            "--eval-every-min", "18",
            "--ckpt-every-min", "15",
            "--hf-repo", HF_REPO,
            "--no-export",
        ],
    ),
    (
        "v3_pro_noreg",
        [
            PY, "-m", "nepmatte.train",
            "--preset", "nepmatte_v2_pro",
            "--init", "/data/init_v4/v3_pro_soup55.pt",
            "--data", DATA,
            "--out", f"{OUT}/nepmatte_v3_pro_noreg",
            "--res", "768x576",
            "--hi-res", "768x576",
            "--hi-frac", "0.70",
            "--batch", "12",
            "--lr", "1.8e-5",
            "--enc-lr-mult", "0.25",
            "--warmup-min", "2.0",
            "--hard-mult", "1.35",
            "--lowcon-dark", "0.70",
            "--minutes", "30",
            "--eval-every-min", "14",
            "--ckpt-every-min", "15",
            "--hf-repo", HF_REPO,
            "--no-export",
        ],
    ),
]

print("=== NEPMATTE v4 DINOv2 BREAKTHROUGH LAUNCH (60 min) ===", flush=True)
procs = []
for name, cmd in jobs:
    logf = open(f"/tmp/logs/{name}.log", "w")
    p = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=logf, stderr=subprocess.STDOUT)
    procs.append((name, p, logf))
    print(f"[orch] LAUNCH {name} pid={p.pid}", flush=True)
    time.sleep(3)

for name, p, logf in procs:
    rc = p.wait()
    logf.close()
    print(f"[orch] FINISHED {name} exit={rc}", flush=True)

print("=== PHASE 2A: 14-Condition No-Regression Hard Eval ===", flush=True)
he_out = f"{OUT}/hard_eval"
os.makedirs(he_out, exist_ok=True)
he_cmd = [
    PY, f"{ROOT}/scripts/hard_eval.py",
    "--ckpt", f"v2_pro_ref=/data/init_v3_140m/v2_pro_final.pt",
    "--ckpt", f"v3_pro_ref=/data/runs_v3/nepmatte_v3_pro_final/ema.pt",
    "--ckpt", f"v3_pro_noreg={OUT}/nepmatte_v3_pro_noreg/ema.pt",
    "--ckpt", f"v4_dinov2_s={OUT}/nepmatte_v4_dinov2_s/ema.pt",
    "--ckpt", f"v4_dinov2_b={OUT}/nepmatte_v4_dinov2_b/ema.pt",
    "--hw", "v2_pro_ref=768x576",
    "--hw", "v3_pro_ref=768x576",
    "--hw", "v3_pro_noreg=768x576",
    "--hw", "v4_dinov2_s=768x576",
    "--hw", "v4_dinov2_b=768x576",
    "--n", "32",
    "--out", he_out,
]
subprocess.run(he_cmd, cwd=ROOT, env=env, check=False)

print("=== PHASE 2B: ONNX Export (fp32 + fp16) & HuggingFace v4/ Upload ===", flush=True)
exp_root = Path(f"{OUT}/exports")
exp_root.mkdir(parents=True, exist_ok=True)
to_export = [
    ("v4_dinov2_b", f"{OUT}/nepmatte_v4_dinov2_b/ema.pt", "768x576"),
    ("v4_dinov2_s", f"{OUT}/nepmatte_v4_dinov2_s/ema.pt", "768x576"),
    ("v3_pro_noreg", f"{OUT}/nepmatte_v3_pro_noreg/ema.pt", "768x576"),
]
for tag, ckpt, hw in to_export:
    if not os.path.exists(ckpt): continue
    od = exp_root / tag
    od.mkdir(exist_ok=True)
    cmd = [PY, "-m", "nepmatte.export", ckpt, "--out", str(od), "--hw", hw]
    print(f"[export] {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=ROOT, env=env, check=False)

from huggingface_hub import HfApi
api = HfApi(token=env["HF_TOKEN"])
for p in sorted(exp_root.rglob("*.onnx")):
    print(f"[hf] upload v4/{p.parent.name}/{p.name}", flush=True)
    api.upload_file(path_or_fileobj=str(p), path_in_repo=f"v4/{p.parent.name}/{p.name}", repo_id=HF_REPO, repo_type="model")
for tag, ckpt, _ in to_export:
    if os.path.exists(ckpt):
        api.upload_file(path_or_fileobj=ckpt, path_in_repo=f"v4/{tag}_ema.pt", repo_id=HF_REPO, repo_type="model")
hp = f"{he_out}/hard_report.json"
if os.path.exists(hp):
    api.upload_file(path_or_fileobj=hp, path_in_repo="v4/hard_report.json", repo_id=HF_REPO, repo_type="model")

print("ALL_V4_DINOV2_COMPLETE!", flush=True)
