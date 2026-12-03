#!/usr/bin/env python3
"""Stress-test NepMatte checkpoints on deliberately DIFFICULT conditions (CPU-only, never touches the GPU trainers).

Takes held-out val subjects (photo + ground-truth alpha), cuts out the foreground and re-photographs it under hard conditions:
camouflage backgrounds, white-on-white, backlight, low light + sensor noise, motion blur, low-res messaging-app recompression,
colour casts, distant / edge-cropped / tilted subjects, a second person behind. Per condition it reports MAD/SAD/Grad/IoU,
the 90th-percentile MAD (tail risk) and the false-positive / false-negative area fractions, then draws a worst-case sheet.

    python scripts/hard_eval.py --ckpt s1=/data/runs/nepmatte_s1_p1/ema.pt --hw s1=512x384 --out /data/hard/s1_v1 --n 24
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from nepmatte.data.gpu_aug import AugConfig, GPUCompositor, box_blur, gauss_blur  # noqa: E402
from nepmatte.data.store import RGBAStore, load_bank  # noqa: E402
from nepmatte.infer import estimate_foreground  # noqa: E402
from nepmatte.metrics import matting_metrics  # noqa: E402
from nepmatte.models import load_checkpoint  # noqa: E402

# name: geometry (scale>1 shrinks subject, rot deg, shift x/y in NDC) + background kind + photometric kind
CASES = {
    "clean_flat": dict(bg="flat"),
    "camouflage": dict(bg="camo"),
    "white_on_white": dict(bg="white", photo="bright"),
    "dark_on_dark": dict(bg="black", photo="dim"),
    "busy_texture": dict(bg="bank"),
    "person_behind": dict(bg="distract"),
    "backlit": dict(bg="glare", photo="backlit"),
    "low_light_noise": dict(bg="bank", photo="lowlight"),
    "motion_blur": dict(bg="bank", photo="motion"),
    "messaging_lowres": dict(bg="bank", photo="lowres"),
    "warm_cast": dict(bg="flat", photo="warm"),
    "far_subject": dict(bg="bank", geo=dict(scale=1.75, shift=(0.0, 0.15))),
    "edge_cropped": dict(bg="bank", geo=dict(scale=0.8, shift=(0.55, 0.0))),
    "tilted_28deg": dict(bg="bank", geo=dict(rot=28.0)),
}


def warp(x, th, hw, pad="zeros"):
    grid = F.affine_grid(th, (x.shape[0], x.shape[1], *hw), align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode=pad, align_corners=False)


def theta(b, s, rot, sx, sy, hw):
    h, w = hw
    a = math.radians(rot)
    th = torch.zeros(b, 2, 3)
    th[:, 0, 0], th[:, 0, 1] = s * math.cos(a), -s * math.sin(a) * (h / w)
    th[:, 1, 0], th[:, 1, 1] = s * math.sin(a) * (w / h), s * math.cos(a)
    th[:, 0, 2], th[:, 1, 2] = sx, sy
    return th


def photometric(img, kind, g):
    if kind is None:
        return img
    if kind == "bright":
        img = img.clamp(1e-4, 1) ** 0.6
    elif kind == "dim":
        img = img.clamp(1e-4, 1) ** 1.8 * 0.8
    elif kind == "backlit":
        img = img * 0.8
    elif kind == "lowlight":
        img = img.clamp(1e-4, 1) ** 1.5 * 0.45
        img = img + torch.randn(img.shape, generator=g) * 0.055
    elif kind == "motion":
        k = 17
        ker = torch.zeros(3, 1, 1, k) + 1.0 / k
        img = F.conv2d(F.pad(img, (k // 2, k // 2, 0, 0), mode="replicate"), ker, groups=3)
    elif kind == "lowres":
        h, w = img.shape[-2:]
        small = F.interpolate(img, size=(int(h * 0.3), int(w * 0.3)), mode="bilinear", antialias=True)
        # emulate JPEG: quantise + blockiness through cv2 round trip
        out = []
        for im in small:
            u8 = (im.permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8)
            _, enc = cv2.imencode(".jpg", u8[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 22])
            out.append(torch.from_numpy(cv2.imdecode(enc, 1)[..., ::-1].copy()).permute(2, 0, 1).float() / 255)
        img = F.interpolate(torch.stack(out), size=(h, w), mode="bilinear")
    elif kind == "warm":
        img = img * torch.tensor([1.25, 1.0, 0.68]).view(1, 3, 1, 1)
    return img.clamp(0, 1)


@torch.no_grad()
def build_cases(store, bank, hw, n, seed=7):
    """Returns {case: (img[B,3,H,W] 0..1, gt alpha[B,1,H,W])} built from the same n val subjects for every case."""
    g = torch.Generator().manual_seed(seed)
    idx = np.linspace(0, len(store) - 1, n).astype(int)
    rgba = torch.from_numpy(store.gather(idx))
    x = rgba.permute(0, 3, 1, 2).float() / 255
    rgb, a = x[:, :3], x[:, 3:]
    Fg = estimate_foreground_t(rgb, a)
    b = len(idx)
    comp = GPUCompositor(bank, hw, AugConfig(p_flat=0, p_camo=0, p_distract=1.0, p_real=0.0, p_degrade=0.0, p_lowcon=0.0, p_motion=0.0, p_lowlight=0.0, p_lowres=0.0, scale=(1.0, 1.0), rot_deg=0.0, shift=0.0, p_flip=0.0), seed=seed)
    out = {}
    for name, c in CASES.items():
        geo = c.get("geo", {})
        th = theta(b, geo.get("scale", 1.0), geo.get("rot", 0.0), *geo.get("shift", (0.0, 0.0)), hw)
        w_ = warp(torch.cat([Fg * a, a], 1), th, hw)
        aw = w_[:, 3:].clamp(0, 1)
        Fw = (w_[:, :3] / (aw + 1e-4)).clamp(0, 1)
        kind = c["bg"]
        if kind == "flat":
            col = torch.tensor([[0.11, 0.29, 0.75], [0.9, 0.9, 0.92], [0.85, 0.2, 0.2], [0.2, 0.6, 0.35]])[torch.arange(b) % 4]
            bg = col.view(b, 3, 1, 1).expand(b, 3, *hw).clone()
        elif kind == "camo":
            mean_c = (Fw * aw).flatten(2).sum(2) / aw.flatten(2).sum(2).clamp_min(1)
            tex = gauss_blur(bank_bg(bank, b, hw, g), 5.0)
            bg = (mean_c.view(b, 3, 1, 1) * 0.8 + tex * 0.2).clamp(0, 1)
        elif kind == "white":
            bg = torch.full((b, 3, *hw), 0.97)
            Fw = Fw * 0.55 + 0.45  # pale clothing / washed-out skin: low contrast to the white wall
        elif kind == "black":
            bg = torch.full((b, 3, *hw), 0.04)
            Fw = Fw * 0.6
        elif kind == "glare":
            yy = torch.linspace(0, 1, hw[0]).view(1, 1, -1, 1).expand(b, 3, *hw)
            bg = (0.78 + 0.22 * yy).clamp(0, 1)
        elif kind == "bank":
            bg = bank_bg(bank, b, hw, g)
        elif kind == "distract":
            # second person behind via the library compositor; reuse its bg (contains the distractor)
            d = comp(rgba, train=True, bg_index=torch.from_numpy((idx * 7919) % len(bank)))
            bg = d["bg"].cpu()
        img = aw * Fw + (1 - aw) * bg
        out[name] = (photometric(img, c.get("photo"), g), aw)
    return out


def bank_bg(bank, b, hw, g):
    ids = torch.randint(0, bank.shape[0], (b,), generator=g)
    return F.interpolate(bank[ids].float() / 255, size=hw, mode="bilinear", antialias=True)


def estimate_foreground_t(rgb, a):
    out = []
    for i in range(rgb.shape[0]):
        f = estimate_foreground(rgb[i].permute(1, 2, 0).numpy().astype(np.float32), a[i, 0].numpy().astype(np.float32), 31, 5)
        out.append(torch.from_numpy(np.ascontiguousarray(f)).permute(2, 0, 1))
    return torch.stack(out).float()


@torch.no_grad()
def run_model(model, img, bs=4):
    ps = []
    for i in range(0, img.shape[0], bs):
        ps.append(model(img[i : i + bs] * 255).float().cpu())
    return torch.cat(ps)


class _OrtModel:
    """Callable with the same contract as the torch model: [B,3,H,W] in 0..255 -> alpha [B,1,H,W] (batch run one by one)."""

    def __init__(self, sess):
        self.sess = sess

    def __call__(self, x):
        outs = [torch.from_numpy(self.sess.run(None, {"image": x[i : i + 1].numpy().astype(np.float32)})[0].astype(np.float32)) for i in range(x.shape[0])]
        return torch.cat(outs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", action="append", default=[], help="name=path (repeatable)")
    ap.add_argument("--onnx", action="append", default=[], help="name=file.onnx (repeatable): evaluate the SHIPPED fp32/fp16/int8 artefact via ORT-CPU (input HxW read from the graph)")
    ap.add_argument("--hw", action="append", default=[], help="name=HxW (default 512x384)")
    ap.add_argument("--data", default="/data/stores")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--threads", type=int, default=6)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)
    hws = {k: tuple(int(v) for v in s.split("x")) for k, s in (h.split("=") for h in a.hw)}
    store = RGBAStore(os.path.join(a.data, "val"))
    bank = load_bank(os.path.join(a.data, "bg_val.npy"), torch.device("cpu"))
    report = {"ts": time.time(), "n": a.n, "models": {}}
    for spec in [("t", s_) for s_ in a.ckpt] + [("o", s_) for s_ in a.onnx]:
        kind, spec = spec
        name, path = spec.split("=", 1)
        hw = hws.get(name, (512, 384))
        t0 = time.time()
        if kind == "o":
            import onnxruntime as ort

            so = ort.SessionOptions()
            so.intra_op_num_threads = a.threads
            sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
            shp = sess.get_inputs()[0].shape
            hw = (int(shp[2]), int(shp[3]))
            model = _OrtModel(sess)
        else:
            model = load_checkpoint(path, build_model=True)[0].eval()
        cases = build_cases(store, bank, hw, a.n)
        res, sheet = {}, []
        for cname, (img, gt) in cases.items():
            pred = run_model(model, img)
            m = matting_metrics(pred, gt)
            mad = m["mad"].numpy()
            fp = ((pred > 0.5) & (gt < 0.5)).flatten(1).float().mean(1).numpy() * 100
            fn = ((pred < 0.5) & (gt > 0.5)).flatten(1).float().mean(1).numpy() * 100
            res[cname] = {k: float(m[k].mean()) for k in ("mad", "sad", "grad", "iou", "unk_mad") if k in m}
            res[cname].update(mad_p90=float(np.percentile(mad, 90)), mad_max=float(mad.max()), fp_pct=float(fp.mean()), fn_pct=float(fn.mean()))
            w = int(mad.argmax())
            comp = pred[w, 0:1] * img[w] + (1 - pred[w, 0:1]) * torch.tensor([0.11, 0.29, 0.75]).view(3, 1, 1)
            row = torch.cat([img[w], gt[w].expand(3, -1, -1), pred[w].expand(3, -1, -1), comp], 2)
            r = (row.permute(1, 2, 0).numpy() * 255).astype(np.uint8).copy()
            cv2.putText(r, f"{cname} MAD {mad[w]:.1f}", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 60, 60), 2)
            sheet.append(r)
            print(f"[{name}] {cname:18s} MAD {res[cname]['mad']:6.2f} p90 {res[cname]['mad_p90']:6.2f} IoU {res[cname]['iou']:.4f} FP {res[cname]['fp_pct']:.2f}% FN {res[cname]['fn_pct']:.2f}%", flush=True)
        grid = np.concatenate(sheet, 0)
        grid = cv2.resize(grid, (grid.shape[1] // 2, grid.shape[0] // 2), interpolation=cv2.INTER_AREA)
        cv2.imwrite(os.path.join(a.out, f"worst_{name}.jpg"), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
        report["models"][name] = {"hw": list(hw), "ckpt": path, "cases": res, "secs": time.time() - t0}
        report["models"][name]["mean_mad"] = float(np.mean([v["mad"] for v in res.values()]))
        report["models"][name]["worst_case"] = max(res, key=lambda k: res[k]["mad"])
    json.dump(report, open(os.path.join(a.out, "hard_report.json"), "w"), indent=1)
    print("wrote", os.path.join(a.out, "hard_report.json"))


if __name__ == "__main__":
    main()
