#!/usr/bin/env python3
"""GPU-session orchestrator: one command, whole session, zero idle GPU.

  python scripts/run_session.py --total-min 710 --data /data/stores --runs /data/runs [--hf-repo user/nepmatte-runs]

Timeline for --total-min 710 (11h50m), everything is wall-clock budgeted:
   0  - ~15  stage box (scripts/stage_gpu_box.sh, run separately *before* this script; it is not counted here)
   preflight (~3 min): all trainers concurrently for ~100 steps -> checks data/compile/throughput, writes preflight.json
   PHASE 1 (~50% of remaining): L1 + S0 + S1 + S2 trained from ImageNet-pretrained encoders, concurrently on the one GPU
   PHASE 2 (~45%): L1 continues (hi-res stage, lower LR restart), S0/S1/S2 + L0 are *distilled* from the final-phase-1 L1 EMA
   FINAL   (~5%+): ONNX fp32/fp16/int8 export, parity, ORT-CPU benchmark of the exported files, results.md, HF upload

Phase-2 students warm-start from their phase-1 EMA weights (S*) so no phase-1 compute is wasted; L0 starts from ImageNet.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time

ROOT = os.path.join(os.path.dirname(__file__), "..")
# (preset, batch@512x384, workers)
# batch sizes sized for ONE 96 GB card shared by 5 concurrent trainers (S nets at 512x384 need ~11 GB per 64 images)
PLAN = {"nepmatte_l1": (64, 6), "nepmatte_s2": (64, 5), "nepmatte_s1": (64, 5), "nepmatte_s0": (80, 4)}


def launch(preset, out, a, minutes, batch, workers, extra=()):
    cmd = [sys.executable, "-m", "nepmatte.train", "--preset", preset, "--out", out, "--data", a.data,
           "--minutes", f"{minutes:.1f}", "--batch", str(batch), "--workers", str(workers),
           "--eval-every-min", "25", "--ckpt-every-min", "10", *extra]
    if a.hf_repo:
        cmd += ["--hf-repo", f"{a.hf_repo}-{preset}-{os.path.basename(out)[-2:]}"]
    if a.compile:
        cmd += ["--compile"]
    os.makedirs(out, exist_ok=True)
    log = open(os.path.join(out, "stdout.log"), "a")
    print("launch:", " ".join(cmd), flush=True)
    return subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env={**os.environ, "PYTHONUNBUFFERED": "1", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})


def wait_all(procs, deadline):
    while procs and time.time() < deadline + 900:
        for k, p in list(procs.items()):
            if p.poll() is not None:
                print(f"[{time.strftime('%H:%M:%S')}] {k} exited rc={p.returncode}", flush=True)
                procs.pop(k)
        time.sleep(10)
    for k, p in procs.items():  # should never happen: trainers are self-limiting. Safety net only.
        print("terminating straggler", k, flush=True)
        p.send_signal(signal.SIGTERM)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--total-min", type=float, default=710)
    ap.add_argument("--elapsed-min", type=float, default=0, help="minutes already used (staging etc.)")
    ap.add_argument("--data", default="/data/stores")
    ap.add_argument("--runs", default="/data/runs")
    ap.add_argument("--hf-repo")
    ap.add_argument("--compile", action="store_true", help="use torch.compile (preflight decides if not given)")
    ap.add_argument("--skip-preflight", action="store_true")
    ap.add_argument("--only", nargs="*", help="subset of presets")
    a = ap.parse_args()
    t0 = time.time()
    plan = {k: v for k, v in PLAN.items() if not a.only or k in a.only}

    if not a.skip_preflight:
        r = subprocess.run([sys.executable, "scripts/preflight.py", "--data", a.data, "--out", os.path.join(a.runs, "_preflight"),
                            "--presets", *plan], cwd=ROOT)
        if r.returncode != 0:
            sys.exit("PREFLIGHT FAILED - fix before burning GPU time")
        pf = json.load(open(os.path.join(a.runs, "_preflight", "preflight.json")))
        a.compile = a.compile or pf.get("compile_ok_and_faster", False)

    remaining = a.total_min - a.elapsed_min - (time.time() - t0) / 60 - 8  # 8 min safety margin
    final_reserve = max(25.0, 0.05 * remaining)
    train_min = remaining - final_reserve
    p1, p2 = 0.52 * train_min, 0.48 * train_min
    print(f"[plan] remaining={remaining:.0f} min  phase1={p1:.0f}  phase2={p2:.0f}  final={final_reserve:.0f}", flush=True)

    # ---------------- phase 1 -------------------------------------------------------------------
    procs = {}
    for preset, (batch, workers) in plan.items():
        procs[preset] = launch(preset, os.path.join(a.runs, preset + "_p1"), a, p1, batch, workers,
                               ["--hi-frac", "0.12" if preset == "nepmatte_l1" else "0.0"])
    wait_all(procs, time.time() + p1 * 60)

    # ---------------- phase 2 -------------------------------------------------------------------
    teacher = os.path.join(a.runs, "nepmatte_l1_p1", "ema.pt")
    procs = {}
    for preset, (batch, workers) in plan.items():
        init = os.path.join(a.runs, preset + "_p1", "ema.pt")
        extra = ["--lr", "1e-3", "--warmup-min", "2", "--hi-frac", "0.12" if preset == "nepmatte_l1" else "0.0"]
        if os.path.exists(init):
            extra += ["--init", init]
        if preset != "nepmatte_l1" and os.path.exists(teacher):
            extra += ["--teacher", teacher, "--kd", "0.6"]
        procs[preset] = launch(preset, os.path.join(a.runs, preset + "_p2"), a, p2 * (1.0), batch, workers, extra)
    if not a.only or "nepmatte_l0" in a.only:  # mid-tier desktop model, distilled from L1
        if os.path.exists(teacher):
            procs["nepmatte_l0"] = launch("nepmatte_l0", os.path.join(a.runs, "nepmatte_l0_p2"), a, p2, 48, 4,
                                          ["--teacher", teacher, "--kd", "0.6", "--hi-frac", "0.1"])
    wait_all(procs, time.time() + p2 * 60)

    # ---------------- final ---------------------------------------------------------------------
    subprocess.run([sys.executable, "scripts/collect_results.py", "--runs", a.runs, "--data", a.data,
                    "--out", os.path.join(a.runs, "RESULTS.md")], cwd=ROOT)
    print(f"[done] total {(time.time()-t0)/60:.0f} min after start of orchestrator", flush=True)


if __name__ == "__main__":
    main()
