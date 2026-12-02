"""Raw uint8 RGBA memmap stores + a fast batch loader.

Why raw memmaps: on the GPU box nothing may be CPU/decode bound. A store is one flat file
`<prefix>.u8` of shape (N,H,W,4) [RGB photo + GT alpha] plus `<prefix>.json` metadata. Batches are gathered
with a single fancy-index (page-cache hits after the first epoch) and shipped to the GPU as uint8; every
augmentation (affine, compositing, colour, noise, blur) then runs on the GPU (see gpu_aug.py).
"""
from __future__ import annotations

import json
import os
import threading
import queue
from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional, Sequence

import numpy as np
import torch


def store_paths(prefix: str):
    return prefix + ".u8", prefix + ".json"


def create_store(prefix: str, n: int, h: int, w: int) -> np.memmap:
    os.makedirs(os.path.dirname(prefix) or ".", exist_ok=True)
    bin_path, _ = store_paths(prefix)
    return np.memmap(bin_path, dtype=np.uint8, mode="w+", shape=(n, h, w, 4))


def write_meta(prefix: str, n: int, h: int, w: int, names: Sequence[str], sources: Sequence[str], weights: Sequence[float]):
    with open(store_paths(prefix)[1], "w") as f:
        json.dump({"n": n, "h": h, "w": w, "names": list(names), "sources": list(sources), "weights": list(weights)}, f)


class RGBAStore:
    def __init__(self, prefix: str):
        bin_path, meta_path = store_paths(prefix)
        with open(meta_path) as f:
            self.meta = json.load(f)
        self.n, self.h, self.w = self.meta["n"], self.meta["h"], self.meta["w"]
        self.arr = np.memmap(bin_path, dtype=np.uint8, mode="r", shape=(self.n, self.h, self.w, 4))
        wts = np.asarray(self.meta.get("weights") or [1.0] * self.n, dtype=np.float64)
        self.p = wts / wts.sum()

    def __len__(self):
        return self.n

    def gather(self, idx: np.ndarray) -> np.ndarray:
        order = np.argsort(idx)  # sorted reads are friendlier to the page cache / NVMe
        out = np.empty((len(idx), self.h, self.w, 4), np.uint8)
        out[order] = self.arr[idx[order]]
        return out


class _BatchIter(torch.utils.data.IterableDataset):
    def __init__(self, prefix: str, batch: int, seed: int, shuffle: bool, limit: Optional[int]):
        self.prefix, self.batch, self.seed, self.shuffle, self.limit = prefix, batch, seed, shuffle, limit

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        wid, nw = (info.id, info.num_workers) if info else (0, 1)
        store = RGBAStore(self.prefix)
        rng = np.random.default_rng(self.seed * 1000 + wid)
        if self.shuffle:
            while True:
                idx = rng.choice(store.n, self.batch, replace=True, p=store.p)
                yield torch.from_numpy(store.gather(idx)), torch.from_numpy(idx)
        else:  # deterministic sweep, sharded over workers
            n = store.n if self.limit is None else min(store.n, self.limit)
            for s in range(wid * self.batch, n, nw * self.batch):
                idx = np.arange(s, min(s + self.batch, n))
                yield torch.from_numpy(store.gather(idx)), torch.from_numpy(idx)


def batch_loader(prefix: str, batch: int, workers: int = 8, seed: int = 0, shuffle: bool = True, limit: Optional[int] = None, prefetch: int = 4):
    ds = _BatchIter(prefix, batch, seed, shuffle, limit)
    return torch.utils.data.DataLoader(
        ds, batch_size=None, num_workers=workers, pin_memory=torch.cuda.is_available(),
        prefetch_factor=prefetch if workers > 0 else None, persistent_workers=workers > 0,
    )


def load_bank(path: str, device) -> torch.Tensor:
    """Background bank: uint8 (N,H,W,3) .npy -> uint8 [N,3,H,W] resident on `device`."""
    arr = np.load(path, mmap_mode="r")
    return torch.from_numpy(np.ascontiguousarray(arr)).permute(0, 3, 1, 2).contiguous().to(device)
