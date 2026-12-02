#!/usr/bin/env python3
"""Qualitative grid: [input | GT alpha | predicted alpha | prediction composited on ID-blue] for val composites and OOD photos."""
import argparse
import os
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from nepmatte.data.gpu_aug import GPUCompositor  # noqa: E402
from nepmatte.data.store import RGBAStore, load_bank  # noqa: E402
from nepmatte.infer import estimate_foreground  # noqa: E402
from nepmatte.models import load_checkpoint  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--data", default="/tmp/data/stores")
ap.add_argument("--out", default="samples.jpg")
ap.add_argument("--hw", default="512x384")
ap.add_argument("--n", type=int, default=5)
a = ap.parse_args()
H, W = (int(v) for v in a.hw.split("x"))
model = load_checkpoint(a.ckpt, build_model=True)[0].eval()
bank = load_bank(os.path.join(a.data, "bg_val.npy"), torch.device("cpu"))
rows = []
for name, mode, off in (("val", "comp", 100), ("ood", "real", 0)):
    st = RGBAStore(os.path.join(a.data, name))
    idx = np.arange(off, off + a.n)
    rgba = torch.from_numpy(st.gather(idx))
    if mode == "comp":
        d = GPUCompositor(bank, (H, W), seed=3)(rgba, train=False, bg_index=torch.from_numpy((idx * 7919) % len(bank)))
        img, gt = d["img"], d["alpha"]
    else:
        x = rgba.permute(0, 3, 1, 2).float() / 255
        x = torch.nn.functional.interpolate(x, size=(H, W), mode="bilinear")
        img, gt = x[:, :3], x[:, 3:]
    with torch.no_grad():
        pred = model(img * 255)
    for i in range(len(idx)):
        im = img[i].permute(1, 2, 0).numpy()
        al = pred[i, 0].numpy()
        F = estimate_foreground(im.astype(np.float32), al.astype(np.float32), 31, 5)
        blue = np.array([28, 74, 190], np.float32) / 255
        comp = al[..., None] * F + (1 - al[..., None]) * blue
        g3 = lambda m: np.repeat(m[..., None], 3, 2)  # noqa: E731
        rows.append(np.concatenate([im, g3(gt[i, 0].numpy()), g3(al), comp], 1))
grid = (np.concatenate(rows, 0) * 255).clip(0, 255).astype(np.uint8)
grid = cv2.resize(grid, (grid.shape[1] // 2, grid.shape[0] // 2), interpolation=cv2.INTER_AREA)
cv2.imwrite(a.out, cv2.cvtColor(grid, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
print("wrote", a.out, grid.shape)
