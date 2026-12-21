"""Batch CLI for schools: a folder of student photos in -> ID-ready photos out.

  python -m nepmatte.cli --model nepmatte_s1_512x384.fp16.onnx --input photos/ --out out/ --bg blue --id-crop --size 413x531
"""
from __future__ import annotations

import argparse
import os
import time

import cv2
import numpy as np

from .infer import Matter, id_crop, parse_color

EXT = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
DEFAULT_MAX_SIDE = 1600


def _bound_working_image(
    rgb: np.ndarray,
    target_size: tuple[int, int] | None,
    max_side: int,
) -> np.ndarray:
    """Downscale `rgb` to a bounded post-processing size without ever upscaling."""
    H, W = rgb.shape[:2]
    if target_size is not None:
        tw, th = target_size
        work_w = min(W, tw * 2)
        work_h = min(H, th * 2)
        if (work_w, work_h) != (W, H):
            return cv2.resize(rgb, (work_w, work_h), interpolation=cv2.INTER_AREA)
        return rgb
    if max_side > 0 and max(H, W) > max_side:
        scale = max_side / max(H, W)
        work_w = max(1, round(W * scale))
        work_h = max(1, round(H * scale))
        return cv2.resize(rgb, (work_w, work_h), interpolation=cv2.INTER_AREA)
    return rgb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bg", default="white", help="white|blue|lightblue|red|gray|green|#RRGGBB|transparent")
    ap.add_argument("--id-crop", action="store_true")
    ap.add_argument("--size", help="final WxH, e.g. 413x531 (3.5x4.5cm @300dpi=413x531)")
    ap.add_argument("--max-side", type=int, default=DEFAULT_MAX_SIDE,
                    help="max working long side in px when --size is omitted (0 disables cap)")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--no-refine", action="store_true")
    ap.add_argument("--save-alpha", action="store_true")
    a = ap.parse_args()
    m = Matter(a.model, a.threads, refine=not a.no_refine)
    files = [a.input] if os.path.isfile(a.input) else sorted(
        os.path.join(a.input, f) for f in os.listdir(a.input) if f.lower().endswith(EXT))
    os.makedirs(a.out, exist_ok=True)
    target_size = tuple(int(v) for v in a.size.lower().split("x")) if a.size else None
    transparent = a.bg == "transparent"
    crop_bg = parse_color("white" if transparent else a.bg)
    t0 = time.time()
    for i, f in enumerate(files):
        bgr = cv2.imread(f, cv2.IMREAD_COLOR)
        if bgr is None:
            print("skip", f)
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        a_low = m.alpha_lowres(rgb)
        if a.id_crop:
            rgb2 = id_crop(rgb, a_low, bg=crop_bg)
            if rgb2.shape != rgb.shape:  # re-run on the crop so framing and matte agree
                rgb = rgb2
                a_low = m.alpha_lowres(rgb)
        work_rgb = _bound_working_image(rgb, target_size, a.max_side)
        alpha = m.refine_alpha(work_rgb, a_low)
        out = m.composite(work_rgb, alpha, None if transparent else a.bg)
        if target_size is not None:
            w, h = target_size
            if out.shape[:2] != (h, w):
                out = cv2.resize(out, (w, h), interpolation=cv2.INTER_AREA)
            if a.save_alpha and alpha.shape[:2] != (h, w):
                alpha = cv2.resize(alpha, (w, h), interpolation=cv2.INTER_AREA)
        stem = os.path.splitext(os.path.basename(f))[0]
        if transparent:
            cv2.imwrite(os.path.join(a.out, stem + ".png"), cv2.cvtColor(out, cv2.COLOR_RGBA2BGRA))
        else:
            cv2.imwrite(os.path.join(a.out, stem + ".jpg"), cv2.cvtColor(out, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
        if a.save_alpha:
            cv2.imwrite(os.path.join(a.out, stem + "_alpha.png"), (alpha.clip(0, 1) * 255).astype(np.uint8))
        print(f"[{i+1}/{len(files)}] {os.path.basename(f)}  {(time.time()-t0)/(i+1)*1000:.0f} ms/img avg", flush=True)


if __name__ == "__main__":
    main()
