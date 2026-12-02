#!/usr/bin/env python3
"""Sanity-check prepared stores: shapes, file sizes, alpha statistics, no all-zero samples, bank dims."""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from nepmatte.data.store import RGBAStore  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/tmp/data/stores")
    a = ap.parse_args()
    ok = True
    for name in ("train", "train_hi", "val", "ood"):
        p = os.path.join(a.data, name)
        if not os.path.exists(p + ".json"):
            print(f"[{'WARN' if name in ('train_hi', 'ood') else 'FAIL'}] missing {name}")
            ok &= name in ("train_hi", "ood")
            continue
        st = RGBAStore(p)
        exp = st.n * st.h * st.w * 4
        size = os.path.getsize(p + ".u8")
        rng = np.random.default_rng(0)
        idx = rng.choice(st.n, min(64, st.n), replace=False)
        al = np.asarray(st.arr[np.sort(idx)][..., 3]) / 255.0
        cov = al.reshape(len(idx), -1).mean(1)
        unk = ((al > 0.01) & (al < 0.99)).reshape(len(idx), -1).mean(1)
        good = size == exp and cov.min() > 0.02 and cov.max() < 0.99
        ok &= good
        print(f"[{'OK' if good else 'FAIL'}] {name}: n={st.n} {st.h}x{st.w} size={size/2**30:.2f}GB coverage mean={cov.mean():.2f} unknown-frac mean={unk.mean():.3f}")
    for b in ("bg_train", "bg_val"):
        p = os.path.join(a.data, b + ".npy")
        if os.path.exists(p):
            arr = np.load(p, mmap_mode="r")
            print(f"[OK] {b}: {arr.shape}")
        else:
            print(f"[FAIL] missing {b}")
            ok = False
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
