"""Procedural portrait-like RGBA generator (head + neck + shoulders + hair wisps with feathered alpha).

Purpose: CI/unit tests and an end-to-end smoke run of the whole training stack with zero downloads. Not a
substitute for real data.
"""
from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np


def _noise_tex(rng, h, w, base, amp=0.08):
    n = rng.normal(0, 1, (h // 8 + 1, w // 8 + 1, 3)).astype(np.float32)
    n = cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC)
    return np.clip(base[None, None] + amp * n, 0, 1)


def make_portrait(rng: np.random.Generator, h: int = 512, w: int = 384) -> np.ndarray:
    """Returns uint8 [h,w,4] = (photo with its own background, alpha)."""
    cx = w * (0.5 + rng.uniform(-0.06, 0.06))
    head_r = w * rng.uniform(0.17, 0.24)
    cy = h * rng.uniform(0.33, 0.42)
    mask = np.zeros((h, w), np.float32)
    cv2.ellipse(mask, (int(cx), int(cy)), (int(head_r), int(head_r * 1.28)), rng.uniform(-6, 6), 0, 360, 1.0, -1)
    nw = head_r * 0.55
    cv2.rectangle(mask, (int(cx - nw), int(cy + head_r)), (int(cx + nw), int(cy + head_r * 1.9)), 1.0, -1)
    sh_y = cy + head_r * 1.65
    pts = np.array(
        [[cx - w * 0.48, h], [cx - w * 0.44, sh_y + h * 0.04], [cx - nw * 1.3, sh_y], [cx + nw * 1.3, sh_y],
         [cx + w * 0.44, sh_y + h * 0.04], [cx + w * 0.48, h]], np.int32)
    cv2.fillPoly(mask, [pts], 1.0)
    # hair wisps: thin semi-transparent strands around the head
    hair = np.zeros_like(mask)
    for _ in range(rng.integers(20, 70)):
        ang = rng.uniform(0, 2 * np.pi)
        r0 = head_r * rng.uniform(0.9, 1.1)
        p0 = (cx + r0 * np.cos(ang), cy + r0 * 1.2 * np.sin(ang))
        L = head_r * rng.uniform(0.15, 0.5)
        p1 = (p0[0] + L * np.cos(ang + rng.normal(0, 0.4)), p0[1] + L * np.sin(ang + rng.normal(0, 0.4)))
        cv2.line(hair, (int(p0[0]), int(p0[1])), (int(p1[0]), int(p1[1])), float(rng.uniform(0.3, 0.9)), 1, cv2.LINE_AA)
    sig = rng.uniform(1.0, 2.2)
    alpha = np.clip(cv2.GaussianBlur(mask, (0, 0), sig) + hair * (1 - mask), 0, 1)

    skin = np.array([rng.uniform(0.45, 0.9), rng.uniform(0.3, 0.7), rng.uniform(0.2, 0.55)], np.float32)
    cloth = rng.uniform(0.05, 0.95, 3).astype(np.float32)
    hair_c = rng.uniform(0.02, 0.25, 3).astype(np.float32)
    fg = _noise_tex(rng, h, w, cloth, 0.05)
    yy, xx = np.mgrid[0:h, 0:w]
    face = ((xx - cx) ** 2 / (head_r**2) + (yy - cy) ** 2 / ((head_r * 1.28) ** 2)) < 1.0
    neck = (np.abs(xx - cx) < nw) & (yy > cy) & (yy < sh_y + 8)
    fg[face | neck] = _noise_tex(rng, h, w, skin, 0.03)[face | neck]
    hair_zone = face & (yy < cy - head_r * 0.35)
    fg[hair_zone] = hair_c
    fg[hair > 0] = hair_c
    bg = _noise_tex(rng, h, w, rng.uniform(0.1, 0.95, 3).astype(np.float32), 0.1)
    photo = alpha[..., None] * fg + (1 - alpha[..., None]) * bg
    return np.concatenate([(photo * 255).astype(np.uint8), (alpha[..., None] * 255).astype(np.uint8)], -1)


def make_backgrounds(rng: np.random.Generator, n: int, h: int = 512, w: int = 384) -> np.ndarray:
    out = np.empty((n, h, w, 3), np.uint8)
    for i in range(n):
        base = rng.uniform(0.05, 0.95, 3).astype(np.float32)
        t = _noise_tex(rng, h, w, base, 0.12)
        for _ in range(rng.integers(0, 6)):
            x0, y0 = rng.integers(0, w - 20), rng.integers(0, h - 20)
            cv2.rectangle(t, (x0, y0), (x0 + rng.integers(10, w // 2), y0 + rng.integers(10, h // 2)), rng.uniform(0, 1, 3).tolist(), -1)
        out[i] = (cv2.GaussianBlur(t, (0, 0), rng.uniform(0, 5)) * 255).clip(0, 255).astype(np.uint8)
    return out



def build_synth_stores(out_dir: str, n_train: int = 64, n_val: int = 16, h: int = 128, w: int = 96, n_bg: int = 24, seed: int = 0, hi: bool = True):
    """Writes train/val/ood stores (+train_hi) and bg_train/bg_val banks - enough to exercise the full stack."""
    import os

    from .store import create_store, write_meta

    rng = np.random.default_rng(seed)
    os.makedirs(out_dir, exist_ok=True)
    specs = [("train", n_train), ("val", n_val), ("ood", max(4, n_val // 4))] + ([("train_hi", max(8, n_train // 2))] if hi else [])
    for name, n in specs:
        hh, ww = (h * 3 // 2, w * 3 // 2) if name == "train_hi" else (h, w)
        mm = create_store(os.path.join(out_dir, name), n, hh, ww)
        for i in range(n):
            mm[i] = make_portrait(rng, hh, ww)
        mm.flush()
        write_meta(os.path.join(out_dir, name), n, hh, ww, [f"synth{i}" for i in range(n)], ["synth"] * n, [1.0] * n)
    np.save(os.path.join(out_dir, "bg_train.npy"), make_backgrounds(rng, n_bg, h, w))
    np.save(os.path.join(out_dir, "bg_val.npy"), make_backgrounds(rng, max(4, n_bg // 3), h, w))
    return out_dir
