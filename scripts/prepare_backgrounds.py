#!/usr/bin/env python3
"""Background bank for compositing: COCO val2017 (3 portrait crops each) + DTD textures + optional dirs.

Output: <out>/bg_train.npy and <out>/bg_val.npy, uint8 (N,H,W,3), disjoint by source image.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import os
from multiprocessing import Pool

import cv2
import numpy as np

cv2.setNumThreads(1)
H, W = 512, 384


def crops(path):
    im = cv2.imread(path, cv2.IMREAD_COLOR)
    if im is None:
        return []
    im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    h, w = im.shape[:2]
    s = H / h
    if w * s < W:  # too narrow: scale by width instead
        s = W / w
    im = cv2.resize(im, (max(W, round(w * s)), max(H, round(h * s))), interpolation=cv2.INTER_AREA)
    h, w = im.shape[:2]
    outs = []
    xs = [(w - W) // 2] if w - W < 40 else [0, (w - W) // 2, w - W]
    for x0 in xs:
        y0 = (h - H) // 2
        outs.append(im[y0 : y0 + H, x0 : x0 + W])
    return outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="/tmp/data/raw/bg")
    ap.add_argument("--out", default="/tmp/data/stores")
    ap.add_argument("--extra", nargs="*", default=[], help="extra image dirs")
    ap.add_argument("--max-train", type=int, default=9000)
    ap.add_argument("--max-val", type=int, default=400)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 8)
    a = ap.parse_args()
    files = []
    for pat in ("**/*.jpg", "**/*.jpeg", "**/*.png"):
        files += glob.glob(os.path.join(a.raw, pat), recursive=True)
    for d in a.extra:
        files += glob.glob(os.path.join(d, "**", "*.*"), recursive=True)
    files = sorted(set(files))
    print("source images:", len(files))
    tr, va = [], []
    with Pool(a.workers) as pool:
        for f, cs in zip(files, pool.imap(crops, files, chunksize=16)):
            (va if int(hashlib.md5(f.encode()).hexdigest(), 16) % 50 == 0 else tr).extend(cs)
    rng = np.random.default_rng(0)
    tr = [tr[i] for i in sorted(rng.choice(len(tr), min(a.max_train, len(tr)), replace=False))]
    va = [va[i] for i in sorted(rng.choice(len(va), min(a.max_val, len(va)), replace=False))]
    os.makedirs(a.out, exist_ok=True)
    np.save(os.path.join(a.out, "bg_train.npy"), np.stack(tr))
    np.save(os.path.join(a.out, "bg_val.npy"), np.stack(va))
    print("bg_train", len(tr), "bg_val", len(va))


if __name__ == "__main__":
    main()
