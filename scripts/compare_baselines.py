#!/usr/bin/env python3
"""Compare NepMatte ONNX exports against public baselines on the held-out stores (CPU only, run next to training).

  python scripts/compare_baselines.py --data /data/stores --models /data/site/models --out /data/live/baselines.json

Baselines (downloaded once, ONNX Runtime CPU): u2net_human_seg (rembg release, 320x320) and RMBG-1.4 (BRIA, quantized, 1024x1024;
CC BY-NC weights, used here only as a research yardstick, never redistributed). Metrics = nepmatte.metrics at store resolution.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
import urllib.request

import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from nepmatte.data.store import RGBAStore  # noqa: E402
from nepmatte.infer import Matter  # noqa: E402
from nepmatte.metrics import matting_metrics  # noqa: E402

BASE = {
    "u2net_human_seg": ("https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2net_human_seg.onnx", 320, "imagenet"),
    "rmbg_1.4_q": ("https://huggingface.co/briaai/RMBG-1.4/resolve/main/onnx/model_quantized.onnx", 1024, "half"),
}


def fetch(name, cache):
    url = BASE[name][0]
    p = os.path.join(cache, name + ".onnx")
    if not os.path.exists(p):
        os.makedirs(cache, exist_ok=True)
        urllib.request.urlretrieve(url, p)
    return p


def run_base(sess, rgb, size, norm):
    h, w = rgb.shape[:2]
    x = torch.from_numpy(rgb).permute(2, 0, 1)[None].float() / 255.0
    x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
    if norm == "imagenet":
        x = (x - torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)) / torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    else:
        x = x - 0.5
    y = sess.run(None, {sess.get_inputs()[0].name: x.numpy().astype(np.float32)})[0]
    y = torch.from_numpy(np.asarray(y)).reshape(1, 1, size, size).float()
    y = (y - y.min()) / (y.max() - y.min() + 1e-8)
    return F.interpolate(y, size=(h, w), mode="bilinear", align_corners=False)[0, 0].numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/data/stores")
    ap.add_argument("--models", default="/data/site/models")
    ap.add_argument("--out", default="/data/live/baselines.json")
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--cache", default="/data/baseline_cache")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    so = ort.SessionOptions()
    so.intra_op_num_threads = a.threads
    cands = {}
    for f in sorted(glob.glob(os.path.join(a.models, "nepmatte_*.fp32.onnx"))):
        cands["nepmatte_" + os.path.basename(f).split("_")[1]] = ("ours", f)
    for k in BASE:
        try:
            cands[k] = ("base", fetch(k, a.cache))
        except Exception as e:  # network optional
            print("skip", k, e)
    res = {}
    for split in ("val", "ood"):
        st = RGBAStore(os.path.join(a.data, split))
        idx = np.linspace(0, st.n - 1, min(st.n, a.n)).astype(int)
        data = st.gather(idx)
        for name, (kind, path) in cands.items():
            rows, t0 = {}, time.time()
            if kind == "ours":
                m = Matter(path, threads=a.threads, refine=True)
            else:
                sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
            for d in data:
                rgb, gt = np.ascontiguousarray(d[..., :3]), d[..., 3].astype(np.float32) / 255.0
                al = m.alpha(rgb) if kind == "ours" else run_base(sess, rgb, BASE[name][1], BASE[name][2])
                mm = matting_metrics(torch.from_numpy(al)[None, None], torch.from_numpy(gt)[None, None])
                for k, v in mm.items():
                    rows.setdefault(k, []).append(float(v[0]))
            res.setdefault(name, {})[split] = {**{k: round(float(np.mean(v)), 3) for k, v in rows.items()},
                                               "n": len(data), "ms_per_img": round(1000 * (time.time() - t0) / len(data), 1)}
            print(name, split, res[name][split], flush=True)
    res["_meta"] = {"ts": time.time(), "note": "MAD/MSE x1e3, SAD/Grad /1e3, store resolution; CPU ORT"}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out + ".tmp", "w"), indent=1)
    os.replace(a.out + ".tmp", a.out)


if __name__ == "__main__":
    main()
