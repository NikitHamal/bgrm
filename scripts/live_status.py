#!/usr/bin/env python3
"""Live status collector for the GPU session (runs on the GPU box, loops forever).

Reads every `<runs>/*/stdout.log`, `nvidia-smi`, and the session start time, then atomically writes
`<live>/status.json` (consumed by site/live.html and by the MoLab live cards).  Optionally renders qualitative sample grids
from the newest EMA checkpoints (`--samples-every-min`) into `<live>/samples_<run>.jpg`.

    python scripts/live_status.py --runs /data/runs --live /data/live --session-min 710 --start-ts <unix>
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import subprocess
import sys
import time

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def gpu_info() -> dict:
    try:
        q = "utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,power.limit"
        out = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout
        v = [float(x) for x in out.strip().split("\n")[0].split(",")]
        return dict(util=v[0], mem_used_gb=round(v[1] / 1024, 1), mem_total_gb=round(v[2] / 1024, 1), temp_c=v[3], power_w=v[4], power_cap_w=v[5])
    except Exception:
        return {}


def parse_run(d: str) -> dict:
    name = os.path.basename(d)
    r = {"name": name, "status": "starting", "train": [], "eval": [], "last": {}, "params_m": None, "budget_min": None}
    f = os.path.join(d, "stdout.log")
    if not os.path.exists(f):
        return r
    try:
        lines = open(f, errors="replace").read().splitlines()
    except Exception:
        return r
    for ln in lines:
        ln = ln.strip()
        if ln.startswith("{") and '"step"' in ln and '"eval"' not in ln:
            try:
                r["train"].append(json.loads(ln))
                if r["status"] == "done":  # training lines after a TRAINING_DONE => relaunched run
                    r["status"] = "training"
            except Exception:
                pass
        elif ln.startswith("EVAL "):
            try:
                r["eval"].append(json.loads(ln[5:]))
            except Exception:
                pass
        elif ln.startswith("RESUMED at step"):  # trainer was stopped (SIGTERM checkpoint) and relaunched: not done any more
            r["status"], r["final_eval"] = "training", None
        elif ln.startswith("FINAL_EVAL"):
            r["final_eval"] = ln
        elif "params, device" in ln:
            m = re.search(r"([\d.]+)M params", ln)
            r["params_m"] = float(m.group(1)) if m else None
        elif ln.startswith("TRAINING_DONE"):
            r["status"] = "done"
        elif ln.startswith("== switching to stage B"):
            r["hires_stage"] = True
    tr = r["train"]
    if tr:
        r["last"] = tr[-1]
        r["status"] = r["status"] if r["status"] == "done" else "training"
        r["age_s"] = round(time.time() - os.path.getmtime(f))
    # downsample curves for the browser
    step = max(1, len(tr) // 240)
    r["curve"] = [{k: t.get(k) for k in ("step", "min", "loss", "img_s", "lr")} for t in tr[::step]]
    r["train"] = []
    ck = os.path.join(d, "last.pt")
    r["ckpt_age_min"] = round((time.time() - os.path.getmtime(ck)) / 60, 1) if os.path.exists(ck) else None
    cfg = os.path.join(d, "run.json")
    if os.path.exists(cfg):
        try:
            r["config"] = json.load(open(cfg))
        except Exception:
            pass
    return r


def render_samples(runs: str, live: str, data: str, only_new_than: dict):
    """Render [input | GT | pred | composite] grids from current EMA checkpoints (small, cheap, on the GPU)."""
    for d in sorted(glob.glob(os.path.join(runs, "*_p[12]"))):
        ck = os.path.join(d, "ema.pt")
        if not os.path.exists(ck) or os.path.getmtime(ck) <= only_new_than.get(ck, 0):
            continue
        name = os.path.basename(d)
        hw = "512x384" if "_l" not in name else "640x480"
        out = os.path.join(live, f"samples_{name}.jpg")
        r = subprocess.run([sys.executable, "scripts/visualize.py", "--ckpt", ck, "--data", data, "--out", out + ".tmp.jpg", "--hw", hw, "--n", "4"],
                           cwd=ROOT, capture_output=True, text=True)
        if r.returncode == 0:
            os.replace(out + ".tmp.jpg", out)
            only_new_than[ck] = os.path.getmtime(ck)
        else:
            print("samples failed", name, r.stderr[-300:], flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="/data/runs")
    ap.add_argument("--live", default="/data/live")
    ap.add_argument("--data", default="/data/stores")
    ap.add_argument("--session-min", type=float, default=710.0)
    ap.add_argument("--start-ts", type=float, default=time.time())
    ap.add_argument("--every", type=float, default=30.0)
    ap.add_argument("--samples-every-min", type=float, default=15.0)
    a = ap.parse_args()
    os.makedirs(a.live, exist_ok=True)
    seen, last_samples = {}, 0.0
    while True:
        runs = [parse_run(d) for d in sorted(glob.glob(os.path.join(a.runs, "*_p[12]")))]
        budgets = {}
        sl0 = os.path.join(a.runs, "session.log")
        if os.path.exists(sl0):
            for ln in open(sl0, errors="replace"):
                m = re.search(r"--out (\S+) .*--minutes (\S+)", ln)
                if ln.startswith("launch:") and m:
                    budgets[os.path.basename(m.group(1))] = float(m.group(2))
        for r in runs:  # ETA from the trainer's own wall-clock budget
            cfgm = budgets.get(r["name"])
            r["budget_min"] = cfgm
            if r["last"] and r["budget_min"]:
                r["progress"] = min(1.0, r["last"]["min"] / r["budget_min"])
                r["eta_min"] = max(0.0, r["budget_min"] - r["last"]["min"]) if r["status"] != "done" else 0.0
        now = time.time()
        elapsed = (now - a.start_ts) / 60
        st = {"ts": now, "iso": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)), "session_min": a.session_min,
              "elapsed_min": round(elapsed, 1), "remaining_min": round(max(0, a.session_min - elapsed), 1), "gpu": gpu_info(),
              "runs": runs, "samples": sorted(os.path.basename(p) for p in glob.glob(os.path.join(a.live, "samples_*.jpg")))}
        sl = os.path.join(a.runs, "session.log")
        if os.path.exists(sl):
            st["session_tail"] = open(sl, errors="replace").read().splitlines()[-12:]
        tmp = os.path.join(a.live, "status.json.tmp")
        json.dump(st, open(tmp, "w"))
        os.replace(tmp, os.path.join(a.live, "status.json"))
        if now - last_samples > a.samples_every_min * 60:
            try:
                render_samples(a.runs, a.live, a.data, seen)
            except Exception as e:  # never let samples kill the status loop
                print("samples error", e, flush=True)
            last_samples = time.time()
        time.sleep(a.every)


if __name__ == "__main__":
    main()
