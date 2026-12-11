#!/usr/bin/env python3
"""Download & merge diverse high-res portrait matting datasets (nobg/P3M-10K, nobg/HIM-2K) from HuggingFace
into NepMatte RGBA memmap stores alongside AISegment so models never overfit to a single dataset.

Usage:
    python scripts/prepare_extra_data.py --stores /data/stores --cache /data/raw_extra
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from nepmatte.data.store import RGBAStore, create_store, write_meta  # noqa: E402
from scripts.prepare_data import cover_crop  # noqa: E402


def _decode_pil(x) -> np.ndarray:
    if isinstance(x, Image.Image):
        return np.asarray(x)
    if isinstance(x, dict):
        if x.get("bytes"):
            return np.asarray(Image.open(io.BytesIO(x["bytes"])))
        if x.get("path"):
            return np.asarray(Image.open(x["path"]))
    if isinstance(x, (bytes, bytearray)):
        return np.asarray(Image.open(io.BytesIO(x)))
    return np.asarray(x)


def _decode_alpha(val) -> np.ndarray | None:
    """Decode single mask or list of per-instance masks (e.g. HIM-2K) into a 2D uint8 alpha."""
    if isinstance(val, (list, tuple)):
        if not val:
            return None
        merged = None
        for item in val:
            a = _decode_alpha(item)
            if a is None:
                continue
            merged = a if merged is None else np.maximum(merged, a)
        return merged
    arr = _decode_pil(val)
    if arr.ndim == 3:
        arr = arr[..., 3] if arr.shape[-1] == 4 else arr[..., 0]
    if arr.ndim != 2:
        return None
    if arr.dtype == np.uint16:
        return (arr // 257).astype(np.uint8)
    return arr.astype(np.uint8)


def _extract_rgb_alpha(row: dict):
    """Handle common HF matting dataset schemas: (image, mask/matte/alpha), list of instance masks, or RGBA."""
    img = None
    alpha = None
    for k in ("image", "img", "rgb", "original_image"):
        if k in row and row[k] is not None:
            img = _decode_pil(row[k])
            break
    for k in ("mask", "matte", "alpha", "label", "segmentation", "gt"):
        if k in row and row[k] is not None:
            alpha = _decode_alpha(row[k])
            break
    if img is None:
        return None
    if img.ndim == 2:
        img = np.stack([img, img, img], -1)
    if alpha is None and img.shape[-1] == 4:
        alpha = img[..., 3].astype(np.uint8)
        img = img[..., :3]
    elif img.shape[-1] == 4:
        img = img[..., :3]
    if alpha is None or alpha.ndim != 2:
        return None
    if alpha.shape[:2] != img.shape[:2]:
        alpha = cv2.resize(alpha, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_AREA)
    cov = (alpha > 127).mean()
    if cov < 0.04 or cov > 0.985:
        return None
    return img.astype(np.uint8), alpha


def load_hf_dataset_pairs(repo_id: str, tag: str, cache_dir: str, token: str, max_items: int = 0):
    from datasets import load_dataset

    print(f"[{tag}] loading {repo_id} from HuggingFace...", flush=True)
    ds = load_dataset(repo_id, cache_dir=cache_dir, token=token)
    splits = list(ds.keys())
    print(f"[{tag}] splits: {[(s, len(ds[s])) for s in splits]}", flush=True)
    items = []
    for sp in splits:
        if "val" in sp.lower() or "test" in sp.lower():
            continue
        sub = ds[sp]
        for i in range(len(sub)):
            if max_items and len(items) >= max_items:
                break
            pair = _extract_rgb_alpha(sub[i])
            if pair is not None:
                items.append((pair[0], pair[1], f"{tag}:{sp}_{i:06d}"))
            if (i + 1) % 1000 == 0:
                print(f"  [{tag}/{sp}] {i+1}/{len(sub)} valid={len(items)}", flush=True)
    print(f"[{tag}] collected {len(items)} valid train pairs", flush=True)
    return items


def append_to_store(prefix: str, extra_items, hw, src_weight: float):
    """Append extra (rgb, alpha, name) pairs to an existing RGBAStore (creating a new merged store atomically)."""
    st = RGBAStore(prefix)
    meta = st.meta
    old_n = st.n
    new_n = old_n + len(extra_items)
    tmp_prefix = prefix + "_merged"
    mm = create_store(tmp_prefix, new_n, hw[0], hw[1])
    chunk = 512
    for s in range(0, old_n, chunk):
        e = min(old_n, s + chunk)
        mm[s:e] = st.arr[s:e]
    names = list(meta["names"])
    sources = list(meta["sources"])
    weights = list(meta["weights"])
    unks = []
    for idx, (rgb, al, name) in enumerate(extra_items):
        ci, ca = cover_crop(rgb, al, hw)
        mm[old_n + idx] = np.concatenate([ci, ca[..., None]], -1)
        unks.append(float(((ca > 3) & (ca < 252)).mean()))
        names.append(name)
        sources.append(name.split(":")[0])
    mm.flush()
    del mm
    med = float(np.median(unks)) if unks else 0.05
    for u in unks:
        weights.append(src_weight * (1.0 + 2.0 * min(u / max(med, 1e-6), 3.0) / 3.0))
    write_meta(tmp_prefix, new_n, hw[0], hw[1], names, sources, weights)
    os.replace(tmp_prefix + ".u8", prefix + ".u8")
    os.replace(tmp_prefix + ".json", prefix + ".json")
    print(f"Merged {prefix}: {old_n} -> {new_n} samples (added {len(extra_items)} @ weight x{src_weight})", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stores", default="/data/stores")
    ap.add_argument("--cache", default="/data/raw_extra")
    ap.add_argument("--token-file", default="/tmp/hf_token")
    ap.add_argument("--p3m-weight", type=float, default=2.5, help="sampling weight boost for P3M-10K vs AISegment")
    ap.add_argument("--him-weight", type=float, default=2.0, help="sampling weight boost for HIM-2K vs AISegment")
    a = ap.parse_args()
    tok = open(a.token_file).read().strip() if os.path.exists(a.token_file) else os.environ.get("HF_TOKEN", "")
    os.makedirs(a.cache, exist_ok=True)

    tr_meta = json.load(open(os.path.join(a.stores, "train.json")))
    existing_sources = set(tr_meta.get("sources", []))

    for repo_id, tag, wt in (
        ("nobg/P3M-10K", "p3m10k", a.p3m_weight),
        ("nobg/HIM-2K", "him2k", a.him_weight),
    ):
        if tag in existing_sources:
            print(f"[{tag}] already merged in {a.stores}/train.json, skipping.")
            continue
        try:
            items = load_hf_dataset_pairs(repo_id, tag, a.cache, tok)
            if not items:
                continue
            append_to_store(os.path.join(a.stores, "train"), items, (512, 384), src_weight=wt)
            if os.path.exists(os.path.join(a.stores, "train_hi.json")):
                append_to_store(os.path.join(a.stores, "train_hi"), items, (768, 576), src_weight=wt)
        except Exception as e:
            print(f"[{tag}] WARNING: failed to merge {repo_id}: {e}", file=sys.stderr, flush=True)

    print("EXTRA DATA MERGE COMPLETE", flush=True)


if __name__ == "__main__":
    main()
