#!/usr/bin/env python3
"""Generate sharded NepCanvas training/validation datasets in parallel on CPU cores."""
from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from nepcanvas.data import generate_dataset_npz


def _worker(args):
    out_path, n_samples, seed, img_size = args
    t0 = time.time()
    generate_dataset_npz(out_path, n_samples=n_samples, seed=seed, img_size=img_size)
    mb = os.path.getsize(out_path) / (1024 * 1024)
    return out_path, n_samples, mb, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="/tmp/nepcanvas_data")
    ap.add_argument("--n-train", type=int, default=64000)
    ap.add_argument("--n-val", type=int, default=4000)
    ap.add_argument("--shards", type=int, default=16)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--img-size", type=int, default=128)
    ap.add_argument("--seed", type=int, default=2083)
    a = ap.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    jobs = []
    per_shard = a.n_train // a.shards
    for i in range(a.shards):
        n = per_shard if i < a.shards - 1 else (a.n_train - per_shard * (a.shards - 1))
        jobs.append((os.path.join(a.out_dir, f"train_{i:02d}.npz"), n, a.seed + i * 97, a.img_size))
    jobs.append((os.path.join(a.out_dir, "val_00.npz"), a.n_val, a.seed + 99999, a.img_size))

    t0 = time.time()
    total_mb = 0.0
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for path, n, mb, dt in ex.map(_worker, jobs):
            total_mb += mb
            print(f"wrote {os.path.basename(path)}: {n} samples, {mb:.1f} MB ({dt:.1f}s)", flush=True)
    print(f"done: train={a.n_train} val={a.n_val} total={total_mb:.1f} MB in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
