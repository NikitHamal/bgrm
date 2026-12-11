#!/usr/bin/env python3
"""NepMatte v2 Flagship Breakthrough GPU Orchestrator (96 GB RTX PRO 6000 Blackwell).

Phases (wall-clock budgeted for a 12 h MoLab GPU session):
  Phase 1 (~4.5 h): Multi-dataset (AISegment + P3M-10K + HIM-2K) concurrent training of:
      * nepmatte_v2_pro (ConvNeXt-Small IN22k->IN1k, 768x576)  — pure flagship accuracy king & teacher
      * nepmatte_v2_l1  (MobileNetV4-Large, 768x576)           — desktop/web flagship
      * nepmatte_v2_s2  (MobileNetV4-Medium, 512x384)          — high-end mobile/tablet
      * nepmatte_v2_s1  (MobileNetV4-Small, 512x384)           — default phone / WASM flagship (~3 MB fp16)
  Phase 2 (~3.5 h): Flagship Knowledge Distillation from nepmatte_v2_pro EMA into v2_s1, v2_s2, v2_l1
                    + high-res 768x576 polish of nepmatte_v2_pro (lower LR, strong hard-case aug).
  Phase 3 (~1.5 h): Quality-gated ONNX export (fp32/fp16/int8) + 14-condition hard_eval.py
                    + compare_baselines.py (vs u2net_human_seg & RMBG-1.4) + upload to HF & GitHub Releases.

Usage:
    python scripts/run_v2_breakthrough.py --data /data/stores --runs /data/runs_v2 --total-min 660
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run_parallel(jobs: list[tuple[str, list[str], str]], log_dir: Path):
    """Launch training jobs in parallel with expandable CUDA segments and wait for all to finish."""
    log_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["PYTHONPATH"] = str(ROOT)
    procs = []
    for name, cmd, log_name in jobs:
        lf = open(log_dir / log_name, "a")
        print(f"[orch] LAUNCH {name}: {' '.join(cmd)}", flush=True)
        p = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT)
        procs.append((name, p, lf))
        time.sleep(8)  # stagger init so DataLoader/VRAM spikes don't collide
    rc = {}
    for name, p, lf in procs:
        code = p.wait()
        lf.close()
        rc[name] = code
        print(f"[orch] FINISHED {name} exit={code}", flush=True)
    return rc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/data/stores")
    ap.add_argument("--runs", default="/data/runs_v2")
    ap.add_argument("--total-min", type=float, default=650.0)
    ap.add_argument("--p1-min", type=float, default=260.0)
    ap.add_argument("--p2-min", type=float, default=210.0)
    ap.add_argument("--hf-repo", default="NikitHamal/nepmatte")
    a = ap.parse_args()

    t0 = time.time()
    runs = Path(a.runs)
    logs = runs / "logs"
    exports = runs / "exports"
    runs.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    exports.mkdir(parents=True, exist_ok=True)

    py = sys.executable

    # ---------------- PHASE 1: Multi-dataset concurrent flagship training ----------------
    print(f"=== PHASE 1 ({a.p1_min:.0f} min): Multi-dataset NepMatte v2 (pro + l1 + s2 + s1) ===", flush=True)
    p1_jobs = [
        (
            "v2_pro_p1",
            [
                py, "-u", "-m", "nepmatte.train",
                "--preset", "nepmatte_v2_pro",
                "--out", str(runs / "nepmatte_v2_pro_p1"),
                "--data", a.data,
                "--minutes", str(a.p1_min),
                "--batch", "24",
                "--res", "512x384",
                "--hi-res", "768x576",
                "--hi-frac", "0.35",
                "--lr", "8e-4",
                "--enc-lr-mult", "0.2",
                "--wd", "0.03",
                "--ema", "0.9993",
                "--workers", "4",
                "--eval-every-min", "20",
                "--ckpt-every-min", "15",
                "--hf-repo", a.hf_repo,
                "--seed", "42",
                "--no-export",
            ],
            "v2_pro_p1.log",
        ),
        (
            "v2_l1_p1",
            [
                py, "-u", "-m", "nepmatte.train",
                "--preset", "nepmatte_v2_l1",
                "--out", str(runs / "nepmatte_v2_l1_p1"),
                "--data", a.data,
                "--minutes", str(a.p1_min),
                "--batch", "32",
                "--res", "512x384",
                "--hi-res", "768x576",
                "--hi-frac", "0.30",
                "--lr", "1.5e-3",
                "--enc-lr-mult", "0.3",
                "--ema", "0.9993",
                "--workers", "4",
                "--eval-every-min", "20",
                "--ckpt-every-min", "15",
                "--seed", "43",
                "--no-export",
            ],
            "v2_l1_p1.log",
        ),
        (
            "v2_s2_p1",
            [
                py, "-u", "-m", "nepmatte.train",
                "--preset", "nepmatte_v2_s2",
                "--out", str(runs / "nepmatte_v2_s2_p1"),
                "--data", a.data,
                "--minutes", str(a.p1_min),
                "--batch", "48",
                "--res", "512x384",
                "--hi-frac", "0.0",
                "--lr", "2e-3",
                "--enc-lr-mult", "0.35",
                "--ema", "0.9993",
                "--workers", "4",
                "--eval-every-min", "20",
                "--ckpt-every-min", "15",
                "--seed", "44",
                "--no-export",
            ],
            "v2_s2_p1.log",
        ),
        (
            "v2_s1_p1",
            [
                py, "-u", "-m", "nepmatte.train",
                "--preset", "nepmatte_v2_s1",
                "--out", str(runs / "nepmatte_v2_s1_p1"),
                "--data", a.data,
                "--minutes", str(a.p1_min),
                "--batch", "64",
                "--res", "512x384",
                "--hi-frac", "0.0",
                "--lr", "2.2e-3",
                "--enc-lr-mult", "0.35",
                "--ema", "0.9993",
                "--workers", "4",
                "--eval-every-min", "20",
                "--ckpt-every-min", "15",
                "--seed", "45",
                "--no-export",
            ],
            "v2_s1_p1.log",
        ),
    ]
    run_parallel(p1_jobs, logs)

    # ---------------- PHASE 2: Pro-to-Student KD + Hi-Res Hard-Case Polish ----------------
    elapsed_min = (time.time() - t0) / 60.0
    p2_budget = min(a.p2_min, max(30.0, a.total_min - elapsed_min - 70.0))
    pro_ckpt = runs / "nepmatte_v2_pro_p1" / "ema.pt"
    print(f"=== PHASE 2 ({p2_budget:.0f} min): Flagship KD from {pro_ckpt} + Hard-Case Polish ===", flush=True)

    p2_jobs = [
        (
            "v2_pro_p2",
            [
                py, "-u", "-m", "nepmatte.train",
                "--preset", "nepmatte_v2_pro",
                "--init", str(pro_ckpt),
                "--out", str(runs / "nepmatte_v2_pro_p2"),
                "--data", a.data,
                "--minutes", str(p2_budget),
                "--batch", "16",
                "--res", "768x576",
                "--hi-frac", "0.0",
                "--lr", "2.5e-4",
                "--enc-lr-mult", "0.2",
                "--ema", "0.999",
                "--hard-mult", "1.8",
                "--lowcon-dark", "0.6",
                "--workers", "4",
                "--eval-every-min", "20",
                "--ckpt-every-min", "15",
                "--hf-repo", a.hf_repo,
                "--seed", "101",
                "--no-export",
            ],
            "v2_pro_p2.log",
        ),
        (
            "v2_l1_p2_kd",
            [
                py, "-u", "-m", "nepmatte.train",
                "--preset", "nepmatte_v2_l1",
                "--init", str(runs / "nepmatte_v2_l1_p1" / "ema.pt"),
                "--teacher", str(pro_ckpt),
                "--kd", "0.6",
                "--out", str(runs / "nepmatte_v2_l1_p2"),
                "--data", a.data,
                "--minutes", str(p2_budget),
                "--batch", "24",
                "--res", "768x576",
                "--hi-frac", "0.0",
                "--lr", "4e-4",
                "--enc-lr-mult", "0.25",
                "--ema", "0.999",
                "--hard-mult", "1.6",
                "--lowcon-dark", "0.6",
                "--workers", "4",
                "--eval-every-min", "20",
                "--ckpt-every-min", "15",
                "--seed", "102",
                "--no-export",
            ],
            "v2_l1_p2.log",
        ),
        (
            "v2_s2_p2_kd",
            [
                py, "-u", "-m", "nepmatte.train",
                "--preset", "nepmatte_v2_s2",
                "--init", str(runs / "nepmatte_v2_s2_p1" / "ema.pt"),
                "--teacher", str(pro_ckpt),
                "--kd", "0.6",
                "--out", str(runs / "nepmatte_v2_s2_p2"),
                "--data", a.data,
                "--minutes", str(p2_budget),
                "--batch", "48",
                "--res", "512x384",
                "--hi-frac", "0.0",
                "--lr", "5e-4",
                "--enc-lr-mult", "0.3",
                "--ema", "0.999",
                "--hard-mult", "1.6",
                "--lowcon-dark", "0.6",
                "--workers", "4",
                "--eval-every-min", "20",
                "--ckpt-every-min", "15",
                "--seed", "103",
                "--no-export",
            ],
            "v2_s2_p2.log",
        ),
        (
            "v2_s1_p2_kd",
            [
                py, "-u", "-m", "nepmatte.train",
                "--preset", "nepmatte_v2_s1",
                "--init", str(runs / "nepmatte_v2_s1_p1" / "ema.pt"),
                "--teacher", str(pro_ckpt),
                "--kd", "0.7",
                "--out", str(runs / "nepmatte_v2_s1_p2"),
                "--data", a.data,
                "--minutes", str(p2_budget),
                "--batch", "64",
                "--res", "512x384",
                "--hi-frac", "0.0",
                "--lr", "6e-4",
                "--enc-lr-mult", "0.3",
                "--ema", "0.999",
                "--hard-mult", "1.8",
                "--lowcon-dark", "0.6",
                "--workers", "4",
                "--eval-every-min", "20",
                "--ckpt-every-min", "15",
                "--seed", "104",
                "--no-export",
            ],
            "v2_s1_p2.log",
        ),
    ]
    run_parallel(p2_jobs, logs)

    # ---------------- PHASE 3: Export + Hard-Case Stress Suite + Baseline Comparison ----------------
    print("=== PHASE 3: Quality-gated ONNX Export + Hard Eval + Baselines ===", flush=True)
    final_models = [
        ("v2_pro", runs / "nepmatte_v2_pro_p2" / "ema.pt", "768x576"),
        ("v2_l1", runs / "nepmatte_v2_l1_p2" / "ema.pt", "768x576"),
        ("v2_s2", runs / "nepmatte_v2_s2_p2" / "ema.pt", "512x384"),
        ("v2_s1", runs / "nepmatte_v2_s1_p2" / "ema.pt", "512x384"),
    ]
    ckpt_args = []
    hw_args = []
    for name, ck, hw in final_models:
        if not ck.exists():
            continue
        ckpt_args += ["--ckpt", f"{name}={ck}"]
        hw_args += ["--hw", f"{name}={hw}"]
        cmd = [
            py, "-m", "nepmatte.export",
            "--ckpt", str(ck),
            "--out", str(exports),
            "--res", hw,
            "--calib", os.path.join(a.data, "val"),
        ]
        print("[export]", " ".join(cmd), flush=True)
        subprocess.run(cmd, cwd=str(ROOT))

    if ckpt_args:
        cmd_hard = [
            py, "scripts/hard_eval.py",
            *ckpt_args, *hw_args,
            "--data", a.data,
            "--out", str(runs / "hard_eval"),
            "--n", "24",
            "--threads", "12",
        ]
        print("[hard_eval]", " ".join(cmd_hard), flush=True)
        subprocess.run(cmd_hard, cwd=str(ROOT))

    cmd_base = [
        py, "scripts/compare_baselines.py",
        "--data", a.data,
        "--models", str(exports),
        "--out", str(runs / "baselines_v2.json"),
        "--n", "120",
        "--threads", "8",
    ]
    print("[baselines]", " ".join(cmd_base), flush=True)
    subprocess.run(cmd_base, cwd=str(ROOT))

    # Upload all final exports & checkpoints to HuggingFace
    try:
        from huggingface_hub import HfApi

        tok = open("/tmp/hf_token").read().strip()
        api = HfApi(token=tok)
        api.create_repo(a.hf_repo, repo_type="model", private=False, exist_ok=True)
        for p in list(exports.glob("*.onnx")) + list(exports.glob("*.json")):
            api.upload_file(path_or_fileobj=str(p), path_in_repo=f"v2/{p.name}", repo_id=a.hf_repo, repo_type="model")
        for name, ck, _ in final_models:
            if ck.exists():
                api.upload_file(path_or_fileobj=str(ck), path_in_repo=f"v2/{name}_ema.pt", repo_id=a.hf_repo, repo_type="model")
        for extra in (runs / "hard_eval" / "hard_report.json", runs / "baselines_v2.json"):
            if extra.exists():
                api.upload_file(path_or_fileobj=str(extra), path_in_repo=f"v2/{extra.name}", repo_id=a.hf_repo, repo_type="model")
        print(f"[hf] Uploaded v2 flagship artifacts to {a.hf_repo}", flush=True)
    except Exception as e:
        print(f"[hf] upload warning: {e}", flush=True)

    print("ALL V2 BREAKTHROUGH PHASES COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
