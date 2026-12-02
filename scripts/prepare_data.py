#!/usr/bin/env python3
"""Build the training/val/OOD RGBA memmap stores (see nepmatte/data/store.py) from raw datasets.

Adapters (raw root = --raw, default /tmp/data/raw):
  aisegment : laurentmih/aisegmentcom-matting-human-datasets (34,427 half-body portraits 600x800, MIT)  -> train/val
  hairfaces : tapakah68/matting-hairfaces (CC BY-NC-ND, 20 pairs)                                      -> ood eval only
  maadaa    : maadaaai/single-person-portrait-matting-dataset samples (CC BY-NC-SA, 6 pairs)           -> ood eval only
  p3m       : optional P3M-10k (--p3m-dir <root containing train/blurred_image,train/mask>), MIT        -> train
  custom    : --custom-dir <dir with images/ and alphas/ same stems> e.g. consented Nepali school photos -> train (weight x3)

Everything is cover-cropped to 3:4 (portrait) and resized to the store resolution (default lo = 512x384 HxW,
hi = 768x576 for the most detail-rich subset). Samples carry sampling weights ~ hair/edge complexity.
Val split is by AISegment *group id* hash (clips of one session never straddle train/val).
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import os
import sys
from multiprocessing import Pool

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from nepmatte.data.store import create_store, write_meta  # noqa: E402

cv2.setNumThreads(1)


def cover_crop(img: np.ndarray, alpha: np.ndarray, hw):
    """Crop to 3:4 around the alpha-weighted horizontal centre, resize to hw=(H,W)."""
    H, W = alpha.shape[:2]
    th, tw = hw
    ar = tw / th
    if W / H > ar:  # too wide -> crop width
        cw = int(round(H * ar))
        ys = alpha.sum(0)
        cx = int((ys * np.arange(W)).sum() / ys.sum()) if ys.sum() > 0 else W // 2
        x0 = int(np.clip(cx - cw // 2, 0, W - cw))
        img, alpha = img[:, x0 : x0 + cw], alpha[:, x0 : x0 + cw]
    else:  # too tall -> crop height from the top (keep heads)
        ch = int(round(W / ar))
        img, alpha = img[:ch], alpha[:ch]
    interp = cv2.INTER_AREA if img.shape[0] > th else cv2.INTER_CUBIC
    img = cv2.resize(img, (tw, th), interpolation=interp)
    alpha = cv2.resize(alpha, (tw, th), interpolation=interp)
    return img, alpha


def read_pair(args):
    img_p, alpha_p, lo_hw, hi_hw, want_hi = args
    try:
        img = cv2.imread(img_p, cv2.IMREAD_COLOR)
        al = cv2.imread(alpha_p, cv2.IMREAD_UNCHANGED)
        if img is None or al is None:
            return None
        if al.ndim == 3:
            al = al[..., 3] if al.shape[2] == 4 else al[..., 0]
        if al.dtype == np.uint16:
            al = (al / 257).astype(np.uint8)
        if al.shape[:2] != img.shape[:2]:
            al = cv2.resize(al, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_AREA)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        cov = (al > 127).mean()
        if cov < 0.04 or cov > 0.985:
            return None
        lo_i, lo_a = cover_crop(img, al, lo_hw)
        unk = float(((lo_a > 3) & (lo_a < 252)).mean())
        lo = np.concatenate([lo_i, lo_a[..., None]], -1)
        hi = None
        if want_hi:
            hi_i, hi_a = cover_crop(img, al, hi_hw)
            hi = np.concatenate([hi_i, hi_a[..., None]], -1)
        return lo, hi, unk
    except Exception as e:  # corrupted sample
        print("skip", img_p, e, file=sys.stderr)
        return None


def collect_aisegment(root):
    """Kaggle ships two identical trees (top-level and matting_human_half/); dedupe by group/clip/name key."""
    imgs = sorted(glob.glob(os.path.join(root, "**", "clip_img", "**", "*.jpg"), recursive=True), key=lambda p: (len(p), p))
    seen, pairs = set(), []
    for p in imgs:
        key = p.split("clip_img/")[1]
        if key in seen:
            continue
        a = p.replace("clip_img", "matting").replace("/clip_", "/matting_").rsplit(".", 1)[0] + ".png"
        if os.path.exists(a):
            seen.add(key)
            pairs.append((p, a, "aisegment:" + key.split("/")[0]))
    return sorted(pairs)


def collect_hairfaces(root):
    import csv

    out = []
    base = os.path.join(root, "matting-hairfaces")
    for r in csv.DictReader(open(os.path.join(base, "df.csv"))):
        out.append((os.path.join(base, r["images"]), os.path.join(base, r["masks"]), "hairfaces:" + r["images"]))
    return out


def collect_maadaa(root):
    base = glob.glob(os.path.join(root, "single-person-portrait-matting-dataset", "*samples"))
    out = []
    for p in sorted(glob.glob(os.path.join(base[0], "*.jpg"))) if base else []:
        a = p[:-4] + ".png"
        if os.path.exists(a):
            out.append((p, a, "maadaa:" + os.path.basename(p)))
    return out


def collect_dir(root, sub_img, sub_alpha, tag):
    out = []
    for p in sorted(glob.glob(os.path.join(root, sub_img, "*"))):
        stem = os.path.splitext(os.path.basename(p))[0]
        c = glob.glob(os.path.join(root, sub_alpha, stem + ".*"))
        if c:
            out.append((p, c[0], f"{tag}:{stem}"))
    return out


def write_store(prefix, pairs, lo_hw, hi_hw, hi_prefix, hi_frac, workers, src_weight):
    """Two-pass friendly writer: results arrive in order, so names stay aligned with kept samples."""
    n = len(pairs)
    mm_lo = create_store(prefix, n, *lo_hw)
    hi_flags = [
        hi_prefix is not None and (int(hashlib.md5(p[0].encode()).hexdigest(), 16) % 1000) < hi_frac * 1000 for p in pairs
    ]
    tasks = [(p[0], p[1], lo_hw, hi_hw, hf) for p, hf in zip(pairs, hi_flags)]
    names, sources, unks, hi_items = [], [], [], []
    with Pool(workers) as pool:
        for i, res in enumerate(pool.imap(read_pair, tasks, chunksize=8)):
            if i % 2000 == 0:
                print(f"  {os.path.basename(prefix)}: {i}/{n} kept {len(names)}", flush=True)
            if res is None:
                continue
            lo, hi, unk = res
            mm_lo[len(names)] = lo
            names.append(pairs[i][2])
            sources.append(pairs[i][2].split(":")[0])
            unks.append(unk)
            if hi is not None:
                hi_items.append((len(names) - 1, hi))
    keep = len(names)
    mm_lo.flush()
    del mm_lo
    # shrink file to kept samples
    with open(prefix + ".u8", "r+b") as f:
        f.truncate(keep * lo_hw[0] * lo_hw[1] * 4)
    med = float(np.median(unks)) if unks else 1.0
    weights = [src_weight * (1.0 + 2.0 * min(u / max(med, 1e-6), 3.0) / 3.0) for u in unks]
    write_meta(prefix, keep, lo_hw[0], lo_hw[1], names, sources, weights)
    print(f"{prefix}: kept {keep}/{n}; median unknown-fraction {med:.4f}")
    if hi_prefix and hi_items:
        mm_hi = create_store(hi_prefix, len(hi_items), *hi_hw)
        hn, hw_ = [], []
        for j, (k, hi) in enumerate(hi_items):
            mm_hi[j] = hi
            hn.append(names[k])
            hw_.append(weights[k])
        mm_hi.flush()
        write_meta(hi_prefix, len(hi_items), hi_hw[0], hi_hw[1], hn, [s.split(":")[0] for s in hn], hw_)
        print(f"{hi_prefix}: {len(hi_items)} hi-res samples")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="/tmp/data/raw")
    ap.add_argument("--out", default="/tmp/data/stores")
    ap.add_argument("--lo", default="512x384", help="HxW")
    ap.add_argument("--hi", default="768x576", help="HxW")
    ap.add_argument("--hi-frac", type=float, default=0.4)
    ap.add_argument("--val-groups", type=int, default=24, help="hash buckets (of 1000) assigned to val")
    ap.add_argument("--limit", type=int, default=0, help="debug: cap number of pairs per source")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 8)
    ap.add_argument("--p3m-dir")
    ap.add_argument("--custom-dir")
    ap.add_argument("--only", nargs="*", help="subset of: train val ood")
    a = ap.parse_args()
    lo_hw = tuple(int(x) for x in a.lo.split("x"))
    hi_hw = tuple(int(x) for x in a.hi.split("x"))
    os.makedirs(a.out, exist_ok=True)
    only = set(a.only or ["train", "val", "ood"])

    ais = collect_aisegment(os.path.join(a.raw, "aisegmentcom-matting-human-datasets"))
    print("aisegment pairs:", len(ais))
    train, val = [], []
    for p in ais:
        g = int(hashlib.md5(p[2].encode()).hexdigest(), 16) % 1000
        (val if g < a.val_groups else train).append((*p[:2], p[2] + "|" + os.path.basename(p[0])))
    extra_w = {}
    if a.p3m_dir:
        train += collect_dir(a.p3m_dir, "train/blurred_image", "train/mask", "p3m")
        val += collect_dir(a.p3m_dir, "validation/P3M-500-P/blurred_image", "validation/P3M-500-P/mask", "p3m500")
    cust = collect_dir(a.custom_dir, "images", "alphas", "custom") if a.custom_dir else []
    if a.limit:
        train, val = train[: a.limit], val[: max(8, a.limit // 10)]
    ood = collect_hairfaces(a.raw) + collect_maadaa(a.raw)

    if "val" in only:
        write_store(os.path.join(a.out, "val"), val, lo_hw, hi_hw, os.path.join(a.out, "val_hi"), 1.0, a.workers, 1.0)
    if "ood" in only and ood:
        write_store(os.path.join(a.out, "ood"), ood, lo_hw, hi_hw, None, 0.0, a.workers, 1.0)
    if "train" in only:
        write_store(os.path.join(a.out, "train"), train + cust, lo_hw, hi_hw, os.path.join(a.out, "train_hi"), a.hi_frac, a.workers, 1.0)
    print("DONE")


if __name__ == "__main__":
    main()
