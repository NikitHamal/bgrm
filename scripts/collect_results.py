#!/usr/bin/env python3
"""Collect final metrics + exported-model benchmarks of all runs into RESULTS.md (+ results.json).

For every run dir `<preset>_p{1,2}` with final_metrics.json: metrics table; then for each exported ONNX file the
ORT-CPU latency (1/2/4 threads) is measured so the numbers in the report are for the *shipped artefacts*."""
from __future__ import annotations

import argparse
import glob
import json
import os
import statistics
import time

import numpy as np


def ort_ms(path, threads, runs=12):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    s = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    shp = s.get_inputs()[0].shape
    x = (np.random.rand(1, 3, int(shp[2]), int(shp[3])) * 255).astype(np.float32)
    for _ in range(2):
        s.run(None, {"image": x})
    ts = []
    for _ in range(runs):
        t = time.perf_counter()
        s.run(None, {"image": x})
        ts.append((time.perf_counter() - t) * 1000)
    return round(statistics.median(ts), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="/data/runs")
    ap.add_argument("--data", default="/data/stores")
    ap.add_argument("--out", default="RESULTS.md")
    a = ap.parse_args()
    rows, bench = [], []
    for d in sorted(glob.glob(os.path.join(a.runs, "*_p[12]"))):
        f = os.path.join(d, "final_metrics.json")
        if not os.path.exists(f):
            continue
        m = json.load(open(f))
        rows.append((os.path.basename(d), m))
        for onnx in sorted(glob.glob(os.path.join(d, "onnx", "*.onnx"))):
            bench.append({"run": os.path.basename(d), "file": os.path.basename(onnx), "mb": round(os.path.getsize(onnx) / 2**20, 2),
                          **{f"ms_t{t}": ort_ms(onnx, t) for t in (1, 2, 4)}})
    keys = ["val_comp/mad", "val_comp/sad", "val_comp/mse", "val_comp/grad", "val_comp/unk_mad", "val_real/mad", "val_real/unk_mad", "ood_real/mad", "ood_real/unk_mad"]
    lines = ["# NepMatte session results\n", "Metrics: MAD/MSE x1e3, SAD & Grad /1e3 (lower is better). `comp` = held-out portraits composited on held-out backgrounds; "
             "`real` = untouched held-out photos; `ood` = out-of-distribution real photos.\n",
             "| run | params(M) | steps | min | " + " | ".join(keys) + " |", "|" + "---|" * (4 + len(keys))]
    for name, m in rows:
        lines.append(f"| {name} | {m['params_m']:.2f} | {m['step']} | {m['minutes']:.0f} | " + " | ".join(f"{m['metrics'].get(k, float('nan')):.3f}" for k in keys) + " |")
    lines += ["\n## Exported artefacts, ONNX Runtime CPU latency (ms, median)\n", "| run | file | MB | 1 thread | 2 threads | 4 threads |", "|---|---|---|---|---|---|"]
    for b in bench:
        lines.append(f"| {b['run']} | {b['file']} | {b['mb']} | {b['ms_t1']} | {b['ms_t2']} | {b['ms_t4']} |")
    open(a.out, "w").write("\n".join(lines) + "\n")
    json.dump({"runs": rows, "bench": bench}, open(a.out.replace(".md", ".json"), "w"), indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
