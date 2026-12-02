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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bg", default="white", help="white|blue|lightblue|red|gray|green|#RRGGBB|transparent")
    ap.add_argument("--id-crop", action="store_true")
    ap.add_argument("--size", help="final WxH, e.g. 413x531 (3.5x4.5cm @300dpi=413x531)")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--no-refine", action="store_true")
    ap.add_argument("--save-alpha", action="store_true")
    a = ap.parse_args()
    m = Matter(a.model, a.threads, refine=not a.no_refine)
    files = [a.input] if os.path.isfile(a.input) else sorted(
        os.path.join(a.input, f) for f in os.listdir(a.input) if f.lower().endswith(EXT))
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    for i, f in enumerate(files):
        bgr = cv2.imread(f, cv2.IMREAD_COLOR)
        if bgr is None:
            print("skip", f)
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        alpha = m.alpha(rgb)
        transparent = a.bg == "transparent"
        if a.id_crop:
            rgb2 = id_crop(rgb, alpha, bg=parse_color("white" if transparent else a.bg))
            if rgb2.shape != rgb.shape:  # re-run on the crop so framing and matte agree
                rgb = rgb2
                alpha = m.alpha(rgb)
        out = m.composite(rgb, alpha, None if transparent else a.bg)
        if a.size:
            w, h = (int(v) for v in a.size.split("x"))
            out = cv2.resize(out, (w, h), interpolation=cv2.INTER_AREA)
        stem = os.path.splitext(os.path.basename(f))[0]
        if transparent:
            cv2.imwrite(os.path.join(a.out, stem + ".png"), cv2.cvtColor(out, cv2.COLOR_RGBA2BGRA))
        else:
            cv2.imwrite(os.path.join(a.out, stem + ".jpg"), cv2.cvtColor(out, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
        if a.save_alpha:
            cv2.imwrite(os.path.join(a.out, stem + "_alpha.png"), (alpha * 255).astype(np.uint8))
        print(f"[{i+1}/{len(files)}] {os.path.basename(f)}  {(time.time()-t0)/(i+1)*1000:.0f} ms/img avg", flush=True)


if __name__ == "__main__":
    main()
