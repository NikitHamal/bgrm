"""Standard matting metrics on alpha in [0,1] (torch tensors [B,1,H,W] or numpy [H,W]).

SAD is reported /1000 and MSE x1000 (Composition-1k convention); `unk_*` metrics are restricted to the
transition band (0<alpha<1 dilated), where matting quality is actually decided.
"""
from __future__ import annotations

from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F

from .losses import sobel, unknown_mask


@torch.no_grad()
def matting_metrics(pred: torch.Tensor, gt: torch.Tensor) -> Dict[str, torch.Tensor]:
    """Per-sample metrics; returns dict of [B] tensors."""
    pred, gt = pred.float().clamp(0, 1), gt.float()
    b = pred.shape[0]
    d = (pred - gt).abs()
    unk = unknown_mask(gt, dilate=10)
    n_unk = unk.flatten(1).sum(1).clamp_min(1)
    px, py = sobel(pred)
    gx, gy = sobel(gt)
    grad = ((px - gx) ** 2 + (py - gy) ** 2).sqrt()
    hard_p, hard_g = (pred > 0.5).float(), (gt > 0.5).float()
    inter = (hard_p * hard_g).flatten(1).sum(1)
    union = ((hard_p + hard_g) > 0).float().flatten(1).sum(1).clamp_min(1)
    # boundary F-measure like IoU on a thin band around the GT edge
    edge_g = unknown_mask(gt, dilate=3)
    return {
        "sad": d.flatten(1).sum(1) / 1000.0,
        "mse": (d**2).flatten(1).mean(1) * 1000.0,
        "mad": d.flatten(1).mean(1) * 1000.0,
        "grad": grad.flatten(1).sum(1) / 1000.0,
        "unk_mad": (d * unk).flatten(1).sum(1) / n_unk * 1000.0,
        "iou": inter / union,
        "edge_mad": (d * edge_g).flatten(1).sum(1) / edge_g.flatten(1).sum(1).clamp_min(1) * 1000.0,
    }


def summarize(rows: Dict[str, list]) -> Dict[str, float]:
    return {k: float(np.mean(v)) for k, v in rows.items()}
