"""Matting losses (all GPU/torch, batched, bf16-safe).

total = multi-scale boundary-weighted L1 + multi-scale soft-BCE-with-logits + soft-Dice
      + Laplacian-pyramid + boundary-focused gradient + composition + trimap CE (aux)
      (+ knowledge-distillation terms when a teacher alpha is supplied)

Why BCE-with-logits + Dice matter (v2):
  Pure sigmoid+L1 has vanishing gradient p*(1-p) when a hard pixel (e.g. dark hair on a dark wall) is
  confidently wrong (logit=-6 vs gt=1 -> grad -0.0025). Soft BCE-with-logits delivers non-vanishing -1.0
  gradient to rescue hard false negatives/positives, while soft Dice directly suppresses isolated blobs.
"""
from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn.functional as F

_G5 = torch.tensor([1, 4, 6, 4, 1], dtype=torch.float32)
_G5 = (_G5[:, None] * _G5[None, :]) / 256.0
_SOBEL_X = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32) / 8.0


def _gauss(x: torch.Tensor) -> torch.Tensor:
    k = _G5.to(x.device, x.dtype).view(1, 1, 5, 5).repeat(x.shape[1], 1, 1, 1)
    return F.conv2d(F.pad(x, (2, 2, 2, 2), mode="reflect"), k, groups=x.shape[1])


def laplacian_pyramid(x: torch.Tensor, levels: int = 5):
    out, cur = [], x
    for _ in range(levels):
        low = _gauss(cur)
        down = low[:, :, ::2, ::2]
        up = F.interpolate(down, size=cur.shape[-2:], mode="bilinear", align_corners=False)
        out.append(cur - _gauss(up))
        cur = down
    return out


def lap_loss(pred: torch.Tensor, gt: torch.Tensor, levels: int = 5) -> torch.Tensor:
    lp, lg = laplacian_pyramid(pred, levels), laplacian_pyramid(gt, levels)
    return sum((2.0**i) * (a - b).abs().mean() for i, (a, b) in enumerate(zip(lp, lg))) / levels


def sobel(x: torch.Tensor):
    kx = _SOBEL_X.to(x.device, x.dtype).view(1, 1, 3, 3)
    ky = kx.transpose(2, 3)
    xp = F.pad(x, (1, 1, 1, 1), mode="replicate")
    return F.conv2d(xp, kx), F.conv2d(xp, ky)


def grad_loss(pred: torch.Tensor, gt: torch.Tensor, weight: Optional[torch.Tensor] = None) -> torch.Tensor:
    px, py = sobel(pred)
    gx, gy = sobel(gt)
    diff = (px - gx).abs() + (py - gy).abs()
    if weight is not None:
        return (diff * weight).mean()
    return diff.mean()


def dice_loss(pred: torch.Tensor, gt: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """Soft Dice loss on alpha in [0,1] to enforce clean global silhouettes and suppress background blobs."""
    p = pred.flatten(1)
    g = gt.flatten(1)
    inter = (p * g).sum(1)
    denom = p.sum(1) + g.sum(1)
    return (1.0 - (2.0 * inter + eps) / (denom + eps)).mean()


def unknown_mask(alpha: torch.Tensor, dilate: int = 0) -> torch.Tensor:
    u = ((alpha > 0.004) & (alpha < 0.996)).to(alpha.dtype)
    if dilate > 0:
        u = F.max_pool2d(u, 2 * dilate + 1, 1, dilate)
    return u


def trimap_from_alpha(alpha: torch.Tensor, dilate: int) -> torch.Tensor:
    """0=bg 1=unknown 2=fg (long). Unknown band widened by `dilate` px (at the given resolution)."""
    fg = (alpha > 0.996).float()
    bg = (alpha < 0.004).float()
    fg_e = -F.max_pool2d(-fg, 2 * dilate + 1, 1, dilate)  # erode fg
    bg_e = -F.max_pool2d(-bg, 2 * dilate + 1, 1, dilate)
    tri = torch.ones_like(alpha, dtype=torch.long)
    tri[bg_e > 0.5] = 0
    tri[fg_e > 0.5] = 2
    return tri[:, 0]


def _down(x: torch.Tensor, s: int) -> torch.Tensor:
    return x if s == 1 else F.avg_pool2d(x, s, s)


def matting_loss(
    out: Dict[str, torch.Tensor],
    alpha: torch.Tensor,
    fg: Optional[torch.Tensor] = None,
    bg: Optional[torch.Tensor] = None,
    teacher_alpha: Optional[torch.Tensor] = None,
    kd_weight: float = 0.5,
    w: Optional[Dict[str, float]] = None,
):
    """out: dict from NepMatte(aux=True) (logits). alpha/fg/bg: ground truth (fg,bg float 0..1, [B,3,H,W])."""
    W = {"l1": 1.0, "bce": 0.35, "dice": 0.20, "lap": 1.0, "grad": 1.0, "comp": 0.5, "tri": 0.25, "sem": 0.25}
    if w:
        W.update(w)
    logs: Dict[str, torch.Tensor] = {}
    a1 = torch.sigmoid(out["l1"].float())
    alpha = alpha.float()

    # multi-scale boundary-weighted L1 + soft-BCE-with-logits (deep supervision at 1/1, 1/2, 1/4)
    l1_total = 0.0
    bce_total = 0.0
    for key, s, wt in (("l1", 1, 1.0), ("l2", 2, 0.5), ("l4", 4, 0.35)):
        logit = out[key].float()
        p = torch.sigmoid(logit)
        g = _down(alpha, s)
        unk = unknown_mask(g, dilate=2)
        wmap = 1.0 + 4.0 * unk
        l1_total = l1_total + wt * ((p - g).abs() * wmap).mean()
        if W["bce"] > 0:
            bce_px = F.binary_cross_entropy_with_logits(logit, g, reduction="none")
            bce_total = bce_total + wt * (bce_px * (1.0 + 2.0 * unk)).mean()
    logs["l1"] = l1_total
    logs["bce"] = bce_total

    # boundary-focused gradient + multi-scale Laplacian + soft Dice
    unk_edge = 1.0 + 4.0 * unknown_mask(alpha, dilate=3)
    lap = lap_loss(a1, alpha)
    gr = grad_loss(a1, alpha, weight=unk_edge)
    dc = dice_loss(a1, alpha)
    logs["lap"], logs["grad"], logs["dice"] = lap, gr, dc
    total = (
        W["l1"] * l1_total
        + W["bce"] * bce_total
        + W["dice"] * dc
        + W["lap"] * lap
        + W["grad"] * gr
    )

    if fg is not None and bg is not None:
        comp_p = a1 * fg.float() + (1 - a1) * bg.float()
        comp_g = alpha * fg.float() + (1 - alpha) * bg.float()
        comp = (comp_p - comp_g).abs().mean() + 0.5 * lap_loss(comp_p.mean(1, keepdim=True), comp_g.mean(1, keepdim=True), 4)
        logs["comp"] = comp
        total = total + W["comp"] * comp

    # aux: trimap CE + coarse semantic alpha at 1/8
    a8 = _down(alpha, 8)
    tri = trimap_from_alpha(a8, dilate=1)
    ce = F.cross_entropy(out["tri8"].float(), tri)
    sem = F.binary_cross_entropy_with_logits(out["l8"].float(), a8)
    logs["tri"], logs["sem"] = ce, sem
    total = total + W["tri"] * ce + W["sem"] * sem

    if teacher_alpha is not None:
        t = teacher_alpha.float()
        kd = (
            (a1 - t).abs().mean()
            + 0.25 * F.binary_cross_entropy_with_logits(out["l1"].float(), t)
            + lap_loss(a1, t)
            + 0.5 * grad_loss(a1, t, weight=1.0 + 3.0 * unknown_mask(t, dilate=3))
        )
        logs["kd"] = kd
        total = total + kd_weight * kd
    logs["total"] = total
    return total, logs
