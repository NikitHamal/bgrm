"""Latency / size / complexity benchmark of candidate architectures (random weights are fine for speed).

  python -m nepmatte.bench --presets nepmatte_s0 nepmatte_s1 --threads 1 2 4 --out docs/results/bench.json

Reports params, GMACs (torch flop counter /2), ONNX size, median ORT-CPU latency for fp32 (and int8 if --int8).
Reference points: 1 thread ~ a slow phone big-core; 4 threads ~ mid-range laptop/phone. Real-device numbers must
still be taken on target hardware (see docs/BENCHMARKING.md).
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import tempfile
import time

import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode

from .export import export_onnx, ort_session
from .models.nepmatte import PRESETS, NepMatte, NepMatteConfig, count_params


def gmacs(model, hw):
    x = torch.rand(1, 3, *hw) * 255
    with FlopCounterMode(display=False) as fc, torch.no_grad():
        model(x)
    return fc.get_total_flops() / 2e9


def bench_one(cfg: NepMatteConfig, hw, threads, runs=15, warm=3):
    model = NepMatte(NepMatteConfig.from_dict({**cfg.to_dict(), "pretrained": False})).eval()
    row = {"name": cfg.name, "encoder": cfg.encoder, "hw": list(hw), "params_m": round(count_params(model), 3), "gmacs": round(gmacs(model, hw), 3)}
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "m.onnx")
        export_onnx(model, p, hw)
        row["onnx_mb"] = round(os.path.getsize(p) / 2**20, 2)
        x = (np.random.rand(1, 3, *hw) * 255).astype(np.float32)
        for t in threads:
            s = ort_session(p, t)
            for _ in range(warm):
                s.run(None, {"image": x})
            ts = []
            for _ in range(runs):
                t0 = time.perf_counter()
                s.run(None, {"image": x})
                ts.append((time.perf_counter() - t0) * 1000)
            row[f"ms_t{t}"] = round(statistics.median(ts), 1)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--presets", nargs="+", default=list(PRESETS))
    ap.add_argument("--encoders", nargs="*", default=[], help="extra timm encoders benchmarked inside the S1 head")
    ap.add_argument("--hw", nargs="*", help="HxW overrides (default: preset infer_hw)")
    ap.add_argument("--threads", nargs="+", type=int, default=[1, 4])
    ap.add_argument("--out", default="bench.json")
    a = ap.parse_args()
    rows = []
    cfgs = [PRESETS[p] for p in a.presets]
    for enc in a.encoders:
        c = NepMatteConfig.from_dict({**PRESETS["nepmatte_s1"].to_dict(), "name": "s1-head+" + enc.split(".")[0], "encoder": enc})
        cfgs.append(c)
    for cfg in cfgs:
        hws = [tuple(int(v) for v in h.split("x")) for h in a.hw] if a.hw else [cfg.infer_hw]
        for hw in hws:
            try:
                r = bench_one(cfg, hw, a.threads)
            except Exception as e:
                r = {"name": cfg.name, "encoder": cfg.encoder, "error": repr(e)[:200]}
            print(json.dumps(r), flush=True)
            rows.append(r)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(rows, open(a.out, "w"), indent=1)
    cols = ["name", "encoder", "hw", "params_m", "gmacs", "onnx_mb"] + [f"ms_t{t}" for t in a.threads]
    print("\n| " + " | ".join(cols) + " |\n|" + "---|" * len(cols))
    for r in rows:
        print("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")


if __name__ == "__main__":
    main()
