"""Graphic-design-aware training losses, teacher-student KD, and evaluation metrics for NepCanvas."""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

from .schema import TEXT_SLOT_INDICES


def _xywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    cx, cy, w, h = boxes.unbind(-1)
    return torch.stack([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dim=-1)


def giou_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    p = _xywh_to_xyxy(pred)
    t = _xywh_to_xyxy(target)

    ix1 = torch.maximum(p[..., 0], t[..., 0])
    iy1 = torch.maximum(p[..., 1], t[..., 1])
    ix2 = torch.minimum(p[..., 2], t[..., 2])
    iy2 = torch.minimum(p[..., 3], t[..., 3])
    inter = (ix2 - ix1).clamp(min=0.0) * (iy2 - iy1).clamp(min=0.0)

    area_p = (p[..., 2] - p[..., 0]).clamp(min=1e-6) * (p[..., 3] - p[..., 1]).clamp(min=1e-6)
    area_t = (t[..., 2] - t[..., 0]).clamp(min=1e-6) * (t[..., 3] - t[..., 1]).clamp(min=1e-6)
    union = (area_p + area_t - inter).clamp(min=1e-6)
    iou = inter / union

    cx1 = torch.minimum(p[..., 0], t[..., 0])
    cy1 = torch.minimum(p[..., 1], t[..., 1])
    cx2 = torch.maximum(p[..., 2], t[..., 2])
    cy2 = torch.maximum(p[..., 3], t[..., 3])
    c_area = ((cx2 - cx1).clamp(min=1e-6) * (cy2 - cy1).clamp(min=1e-6)).clamp(min=1e-6)
    giou = iou - (c_area - union) / c_area

    loss = (1.0 - giou) * mask
    return loss.sum() / mask.sum().clamp(min=1.0)


def text_overlap_penalty(boxes: torch.Tensor, presence: torch.Tensor) -> torch.Tensor:
    idx = list(TEXT_SLOT_INDICES)
    tb = _xywh_to_xyxy(boxes[:, idx, :])
    tp = presence[:, idx]
    t = tb.shape[1]
    pen = boxes.new_tensor(0.0)
    pairs = 0
    for i in range(t):
        for j in range(i + 1, t):
            ix1 = torch.maximum(tb[:, i, 0], tb[:, j, 0])
            iy1 = torch.maximum(tb[:, i, 1], tb[:, j, 1])
            ix2 = torch.minimum(tb[:, i, 2], tb[:, j, 2])
            iy2 = torch.minimum(tb[:, i, 3], tb[:, j, 3])
            inter = (ix2 - ix1).clamp(min=0.0) * (iy2 - iy1).clamp(min=0.0)
            w = tp[:, i] * tp[:, j]
            pen = pen + (inter * w).mean()
            pairs += 1
    return pen / max(1, pairs)


def wcag_contrast_loss(palette: torch.Tensor, presence: torch.Tensor) -> torch.Tensor:
    lum = (
        0.2126 * (palette[..., 0].clamp(1e-4, 1.0) ** 2.2)
        + 0.7152 * (palette[..., 1].clamp(1e-4, 1.0) ** 2.2)
        + 0.0722 * (palette[..., 2].clamp(1e-4, 1.0) ** 2.2)
    )
    scrim_w = presence[:, 5].clamp(0.0, 1.0) * 0.5
    bg_lum = (1.0 - scrim_w) * (0.55 * lum[:, 0] + 0.45 * lum[:, 1]) + scrim_w * lum[:, 2]

    def _ratio(l1: torch.Tensor, l2: torch.Tensor) -> torch.Tensor:
        hi = torch.maximum(l1, l2)
        lo = torch.minimum(l1, l2)
        return (hi + 0.05) / (lo + 0.05)

    r_head = _ratio(lum[:, 3], bg_lum)
    r_sub = _ratio(lum[:, 4], bg_lum)
    return F.relu(5.2 - r_head).mean() + 0.7 * F.relu(4.6 - r_sub).mean()


def margin_boundary_loss(boxes: torch.Tensor, presence: torch.Tensor, margin: float = 0.05) -> torch.Tensor:
    idx = list(TEXT_SLOT_INDICES)
    tb = _xywh_to_xyxy(boxes[:, idx, :])
    tp = presence[:, idx]
    viol = (
        F.relu(margin - tb[..., 0])
        + F.relu(margin - tb[..., 1])
        + F.relu(tb[..., 2] - (1.0 - margin))
        + F.relu(tb[..., 3] - (1.0 - margin))
    )
    return (viol * tp).sum() / tp.sum().clamp(min=1.0)


def alignment_coherence_loss(boxes: torch.Tensor, presence: torch.Tensor) -> torch.Tensor:
    """Encourage left/center/right alignment consistency across headline & subheadline."""
    p23 = (presence[:, 2] * presence[:, 3]).clamp(0.0, 1.0)
    left_diff = ((boxes[:, 2, 0] - 0.5 * boxes[:, 2, 2]) - (boxes[:, 3, 0] - 0.5 * boxes[:, 3, 2])).abs()
    cx_diff = (boxes[:, 2, 0] - boxes[:, 3, 0]).abs()
    right_diff = ((boxes[:, 2, 0] + 0.5 * boxes[:, 2, 2]) - (boxes[:, 3, 0] + 0.5 * boxes[:, 3, 2])).abs()
    min_misalign = torch.minimum(torch.minimum(left_diff, cx_diff), right_diff)
    return (min_misalign * p23).sum() / p23.sum().clamp(min=1.0)


def compute_design_loss(
    preds: Tuple[torch.Tensor, ...],
    targets: Dict[str, torch.Tensor],
    teacher_preds: Optional[Tuple[torch.Tensor, ...]] = None,
    kd_weight: float = 0.45,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute design loss in FP32 (autocast-safe for BCE and power ops)."""
    with torch.amp.autocast(device_type=preds[0].device.type, enabled=False):
        p_boxes, p_pres, p_props, p_pal, p_style = [x.float() for x in preds]
        t_boxes = targets["boxes"].float()
        t_pres = targets["presence"].float()
        t_props = targets["layer_props"].float()
        t_pal = targets["palette"].float()
        t_style = targets["global_style"].float()

        mask = (t_pres > 0.5).float()
        l_box_l1 = (F.smooth_l1_loss(p_boxes, t_boxes, reduction="none").mean(-1) * mask).sum() / mask.sum().clamp(min=1.0)
        l_giou = giou_loss(p_boxes, t_boxes, mask)
        l_pres = F.binary_cross_entropy(p_pres.clamp(1e-5, 1.0 - 1e-5), t_pres)
        l_props = (F.smooth_l1_loss(p_props, t_props, reduction="none").mean(-1) * mask).sum() / mask.sum().clamp(min=1.0)
        l_pal = F.smooth_l1_loss(p_pal, t_pal)
        l_style = F.smooth_l1_loss(p_style, t_style)

        # Aesthetic structural regularizers
        l_ov = text_overlap_penalty(p_boxes, t_pres)
        l_wcag = wcag_contrast_loss(p_pal, t_pres)
        l_margin = margin_boundary_loss(p_boxes, t_pres)
        l_align = alignment_coherence_loss(p_boxes, t_pres)

        total = (
            5.0 * l_box_l1
            + 2.0 * l_giou
            + 1.2 * l_pres
            + 2.5 * l_props
            + 3.5 * l_pal
            + 2.0 * l_style
            + 4.0 * l_ov
            + 0.35 * l_wcag
            + 2.0 * l_margin
            + 0.8 * l_align
        )

        l_kd_val = 0.0
        if teacher_preds is not None and kd_weight > 0.0:
            tb, tp, tpr, tpal, tst = [x.detach().float() for x in teacher_preds]
            kd_box = (F.smooth_l1_loss(p_boxes, tb, reduction="none").mean(-1) * mask).sum() / mask.sum().clamp(min=1.0)
            kd_pres = F.mse_loss(p_pres, tp)
            kd_props = (F.smooth_l1_loss(p_props, tpr, reduction="none").mean(-1) * mask).sum() / mask.sum().clamp(min=1.0)
            kd_pal = F.smooth_l1_loss(p_pal, tpal)
            kd_style = F.smooth_l1_loss(p_style, tst)
            l_kd = 4.0 * kd_box + 1.0 * kd_pres + 2.0 * kd_props + 3.0 * kd_pal + 1.5 * kd_style
            total = total + kd_weight * l_kd
            l_kd_val = float(l_kd.detach().item())

        metrics = {
            "loss": float(total.detach().item()),
            "box_l1": float(l_box_l1.detach().item()),
            "giou": float(l_giou.detach().item()),
            "pres": float(l_pres.detach().item()),
            "props": float(l_props.detach().item()),
            "pal": float(l_pal.detach().item()),
            "style": float(l_style.detach().item()),
            "ov": float(l_ov.detach().item()),
            "wcag": float(l_wcag.detach().item()),
            "kd": l_kd_val,
        }
        return total, metrics


@torch.no_grad()
def evaluate_batch_metrics(
    preds: Tuple[torch.Tensor, ...],
    targets: Dict[str, torch.Tensor],
) -> Dict[str, float]:
    p_boxes, p_pres, p_props, p_pal, p_style = [x.float() for x in preds]
    t_boxes = targets["boxes"].float()
    t_pres = targets["presence"].float()
    mask = (t_pres > 0.5).float()

    p = _xywh_to_xyxy(p_boxes)
    t = _xywh_to_xyxy(t_boxes)
    ix1 = torch.maximum(p[..., 0], t[..., 0])
    iy1 = torch.maximum(p[..., 1], t[..., 1])
    ix2 = torch.minimum(p[..., 2], t[..., 2])
    iy2 = torch.minimum(p[..., 3], t[..., 3])
    inter = (ix2 - ix1).clamp(min=0.0) * (iy2 - iy1).clamp(min=0.0)
    area_p = (p[..., 2] - p[..., 0]).clamp(min=1e-6) * (p[..., 3] - p[..., 1]).clamp(min=1e-6)
    area_t = (t[..., 2] - t[..., 0]).clamp(min=1e-6) * (t[..., 3] - t[..., 1]).clamp(min=1e-6)
    iou = inter / (area_p + area_t - inter).clamp(min=1e-6)
    miou = (iou * mask).sum() / mask.sum().clamp(min=1.0)

    pres_acc = ((p_pres > 0.5) == (t_pres > 0.5)).float().mean()
    pal_mae_255 = (p_pal - targets["palette"].float()).abs().mean() * 255.0

    lum = 0.2126 * (p_pal[..., 0] ** 2.2) + 0.7152 * (p_pal[..., 1] ** 2.2) + 0.0722 * (p_pal[..., 2] ** 2.2)
    scrim_w = (p_pres[:, 5] > 0.45).float() * 0.5
    bg_lum = (1.0 - scrim_w) * (0.55 * lum[:, 0] + 0.45 * lum[:, 1]) + scrim_w * lum[:, 2]
    ratio = (torch.maximum(lum[:, 3], bg_lum) + 0.05) / (torch.minimum(lum[:, 3], bg_lum) + 0.05)
    wcag_aa_rate = (ratio >= 4.5).float().mean()

    ov = text_overlap_penalty(p_boxes, (p_pres > 0.45).float())

    return {
        "miou": float(miou.item()),
        "pres_acc": float(pres_acc.item()),
        "pal_mae_255": float(pal_mae_255.item()),
        "wcag_aa_rate": float(wcag_aa_rate.item()),
        "text_overlap": float(ov.item()),
    }
