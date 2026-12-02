#!/usr/bin/env python3
"""~3 minute dress rehearsal on the real stores: every trainer runs concurrently for ~80 steps (both stages for L1),
eval + checkpoint paths included. Fails loudly (non-zero) on any error; reports img/s and torch.compile benefit."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

ROOT = os.path.join(os.path.dirname(__file__), "..")


def last_ips(log):
    best = 0.0
    for line in open(log):
        if line.startswith("{") and '"img_s"' in line:
            best = json.loads(line)["img_s"]
    return best


def run(presets, out, data, compile_, batches):
    procs = {}
    for p in presets:
        d = os.path.join(out, p + ("_c" if compile_ else ""))
        os.makedirs(d, exist_ok=True)
        cmd = [sys.executable, "-m", "nepmatte.train", "--preset", p, "--out", d, "--data", data, "--batch", str(batches.get(p, 64)),
               "--minutes", "30", "--max-steps", "150", "--workers", "4", "--no-export", "--eval-n", "64", "--hi-frac", "0.0"]
        if compile_:
            cmd.append("--compile")
        procs[p] = (subprocess.Popen(cmd, cwd=ROOT, stdout=open(os.path.join(d, "stdout.log"), "w"), stderr=subprocess.STDOUT), d)
    res, ok = {}, True
    for p, (pr, d) in procs.items():
        rc = pr.wait()
        log = os.path.join(d, "stdout.log")
        res[p] = {"rc": rc, "img_s": last_ips(log) if rc == 0 else 0.0}
        if rc != 0:
            ok = False
            print(f"--- {p} FAILED (rc={rc}); tail:\n" + "".join(open(log).readlines()[-25:]))
    return ok, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/data/stores")
    ap.add_argument("--out", default="/data/runs/_preflight")
    ap.add_argument("--presets", nargs="+", default=["nepmatte_l1", "nepmatte_s2", "nepmatte_s1", "nepmatte_s0"])
    a = ap.parse_args()
    import torch

    assert torch.cuda.is_available(), "no CUDA device visible"
    print("GPU:", torch.cuda.get_device_name(0), f"{torch.cuda.get_device_properties(0).total_memory/2**30:.0f} GB", flush=True)
    batches = {"nepmatte_l1": 64, "nepmatte_s2": 128, "nepmatte_s1": 128, "nepmatte_s0": 160}
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    ok, plain = run(a.presets, a.out, a.data, False, batches)
    if not ok:
        sys.exit(1)
    # hi-res stage rehearsal for the preset that uses it (L1): 1 minute budget, switch immediately
    d = os.path.join(a.out, "l1_hi")
    os.makedirs(d, exist_ok=True)
    r = subprocess.run([sys.executable, "-m", "nepmatte.train", "--preset", "nepmatte_l1", "--out", d, "--data", a.data, "--batch", "64",
                        "--minutes", "0.6", "--hi-frac", "0.99", "--workers", "4", "--no-export", "--eval-n", "32"], cwd=ROOT,
                       stdout=open(os.path.join(d, "stdout.log"), "w"), stderr=subprocess.STDOUT)
    if r.returncode != 0:
        print("".join(open(os.path.join(d, "stdout.log")).readlines()[-25:]))
        sys.exit("hi-res stage rehearsal failed")
    ok2, comp = run(a.presets, a.out, a.data, True, batches)
    faster = ok2 and sum(comp[p]["img_s"] for p in comp) > 1.15 * sum(plain[p]["img_s"] for p in plain)
    out = {"plain": plain, "compiled": comp if ok2 else "FAILED", "compile_ok_and_faster": bool(faster),
           "minutes": round((time.time() - t0) / 60, 1)}
    json.dump(out, open(os.path.join(a.out, "preflight.json"), "w"), indent=1)
    print("PREFLIGHT_OK", json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
