"""Deployment-side inference (numpy/OpenCV + ONNX Runtime). The same pre/post-processing is mirrored in
apps/web/main.js and apps/android/.../MatteEngine.kt.

pipeline: letterbox(edge-replicate) -> model -> crop -> resize to source -> [guided-filter snap] -> alpha
          alpha + Blur-Fusion foreground colours -> composite on a flat ID-card colour
"""
from __future__ import annotations

from typing import Optional, Tuple, Union

import cv2
import numpy as np

COLORS = {"white": (255, 255, 255), "blue": (28, 74, 190), "lightblue": (110, 160, 235), "red": (200, 20, 25),
          "gray": (160, 160, 165), "green": (40, 140, 75)}


def parse_color(c: Union[str, Tuple[int, int, int]]) -> Tuple[int, int, int]:
    if isinstance(c, tuple):
        return c
    if c in COLORS:
        return COLORS[c]
    c = c.lstrip("#")
    return tuple(int(c[i : i + 2], 16) for i in (0, 2, 4))  # type: ignore[return-value]


def guided_filter(guide: np.ndarray, src: np.ndarray, r: int, eps: float) -> np.ndarray:
    """Classic He et al. guided filter, single-channel float32 images in 0..1."""
    k = (2 * r + 1, 2 * r + 1)
    mean = lambda x: cv2.boxFilter(x, -1, k, normalize=True)  # noqa: E731
    mi, mp = mean(guide), mean(src)
    cov = mean(guide * src) - mi * mp
    var = mean(guide * guide) - mi * mi
    a = cov / (var + eps)
    b = mp - a * mi
    return mean(a) * guide + mean(b)


def estimate_foreground(img: np.ndarray, alpha: np.ndarray, r1: int = 45, r2: int = 6) -> np.ndarray:
    """Blur-Fusion (Forte & Pitie): img float32 HxWx3 0..1, alpha float32 HxW -> foreground colours."""
    a = alpha[..., None]

    def blur(x, r):
        return cv2.blur(x, (r, r))[..., None] if x.ndim == 2 else cv2.blur(x, (r, r))

    def bf(F, B, r):
        ba = blur(alpha, r).reshape(alpha.shape + (1,))
        bF = blur(F * a, r) / (ba + 1e-5)
        bB = blur(B * (1 - a), r) / ((1 - ba) + 1e-5)
        Fn = bF + a * (img - a * bF - (1 - a) * bB)
        return np.clip(Fn, 0, 1), bB

    F1, bB = bf(img, img, r1)
    return bf(F1, bB, r2)[0]


class Matter:
    def __init__(self, model_path: str, threads: int = 0, refine: bool = True):
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(model_path, so, providers=["CPUExecutionProvider"])
        shp = self.sess.get_inputs()[0].shape
        self.h, self.w = int(shp[2]), int(shp[3])
        self.refine = refine

    def _letterbox(self, rgb: np.ndarray):
        H, W = rgb.shape[:2]
        s = min(self.h / H, self.w / W)
        nh, nw = max(1, round(H * s)), max(1, round(W * s))
        small = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        top, left = (self.h - nh) // 2, (self.w - nw) // 2
        padded = cv2.copyMakeBorder(small, top, self.h - nh - top, left, self.w - nw - left, cv2.BORDER_REPLICATE)
        return padded, (top, left, nh, nw)

    def alpha_lowres(self, rgb: np.ndarray):
        padded, box = self._letterbox(rgb)
        x = padded.transpose(2, 0, 1)[None].astype(np.float32)
        a = self.sess.run(None, {"image": x})[0][0, 0]
        top, left, nh, nw = box
        return a[top : top + nh, left : left + nw]

    def refine_alpha(self, rgb: np.ndarray, alpha_lowres: np.ndarray) -> np.ndarray:
        """Upsample low-res alpha to `rgb` size and optionally snap soft edges with guided filter."""
        H, W = rgb.shape[:2]
        a = cv2.resize(alpha_lowres, (W, H), interpolation=cv2.INTER_CUBIC).clip(0, 1)
        if self.refine:  # snap soft edges to real image edges ONLY inside the transition band (preserves dark-on-dark interiors)
            g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
            r = max(2, int(round(min(H, W) / 160)))
            gf = guided_filter(g, a, r, 1e-4).clip(0, 1)
            band = ((a > 0.015) & (a < 0.985)).astype(np.float32)
            k = 2 * r + 1
            band = cv2.boxFilter(cv2.dilate(band, np.ones((k, k), np.uint8)), -1, (k, k), normalize=True)
            a = (band * gf + (1.0 - band) * a).clip(0, 1)
        return a.astype(np.float32)

    def alpha(self, rgb: np.ndarray) -> np.ndarray:
        """rgb uint8 HxWx3 -> alpha float32 HxW (0..1) at the source resolution."""
        return self.refine_alpha(rgb, self.alpha_lowres(rgb))

    @staticmethod
    def composite(rgb: np.ndarray, alpha: np.ndarray, bg: Union[str, Tuple[int, int, int], None] = "white") -> np.ndarray:
        """Returns RGBA (bg=None) or RGB uint8 composite on a flat colour."""
        img = rgb.astype(np.float32) / 255.0
        F = estimate_foreground(img, alpha, r1=max(5, min(rgb.shape[:2]) // 12), r2=5)
        if bg is None:
            return np.dstack([(F * 255).astype(np.uint8), (alpha * 255).astype(np.uint8)])
        c = np.array(parse_color(bg), np.float32) / 255.0
        out = alpha[..., None] * F + (1 - alpha[..., None]) * c
        return (out * 255 + 0.5).astype(np.uint8)


def id_crop(rgb: np.ndarray, alpha: np.ndarray, aspect: float = 3 / 4, top_margin: float = 0.07, bg=(255, 255, 255)) -> np.ndarray:
    """Heuristic ID framing: 3:4 crop around the subject bbox (head top margin), padded with `bg` if needed."""
    ys, xs = np.where(alpha > 0.5)
    if len(ys) == 0:
        return rgb
    H, W = rgb.shape[:2]
    aH, aW = alpha.shape[:2]
    sy, sx = H / aH, W / aW
    y0 = ys.min() * sy
    y1 = max(y0, (ys.max() + 1) * sy - 1)
    x0 = xs.min() * sx
    x1 = max(x0, (xs.max() + 1) * sx - 1)
    ch = (y1 - y0) * (1 + top_margin)
    cw = ch * aspect
    cx = (x0 + x1) / 2
    top = y0 - (y1 - y0) * top_margin
    X0, Y0, X1, Y1 = int(cx - cw / 2), int(top), int(cx + cw / 2), int(top + ch)
    pad = max(0, -X0, -Y0, X1 - W, Y1 - H)
    if pad:
        rgb = cv2.copyMakeBorder(rgb, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=bg)
        X0, Y0, X1, Y1 = X0 + pad, Y0 + pad, X1 + pad, Y1 + pad
    return rgb[max(0, Y0) : Y1, max(0, X0) : X1]
