"""Deterministic aesthetic rectifier for NepCanvas.

Enforces production-grade graphic design invariants on raw neural predictions:
1. Safe margins per aspect ratio (including 9:16 Story UI safe zones).
2. Soft 12-column / 8pt grid snapping for crisp typographic alignment.
3. Devanagari matra & shirorekha vertical headroom preservation.
4. Text-on-text and text-on-subject-face non-overlap resolution.
5. WCAG AA/AAA contrast enforcement for text ink against local canvas/scrim color.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

from .schema import FORMATS, NUM_SLOTS, PALETTE_ROLES, SLOTS, TEXT_SLOT_INDICES

# Safe margins (left, top, right, bottom) in normalized [0, 1] canvas coordinates
SAFE_MARGINS: Dict[str, Tuple[float, float, float, float]] = {
    "ig_post_4x5": (0.065, 0.06, 0.065, 0.065),
    "ig_square_1x1": (0.065, 0.065, 0.065, 0.065),
    "story_9x16": (0.065, 0.11, 0.065, 0.13),  # Instagram/TikTok story UI safe area
    "yt_thumb_16x9": (0.05, 0.065, 0.05, 0.075),
    "fb_banner_16x9": (0.055, 0.07, 0.055, 0.07),
}


def relative_luminance(rgb01: np.ndarray) -> float:
    c = np.clip(np.asarray(rgb01, dtype=np.float64), 0.0, 1.0)
    lin = np.where(c <= 0.03928, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return float(0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2])


def contrast_ratio(rgb1: np.ndarray, rgb2: np.ndarray) -> float:
    l1 = relative_luminance(rgb1)
    l2 = relative_luminance(rgb2)
    hi, lo = max(l1, l2), min(l1, l2)
    return (hi + 0.05) / (lo + 0.05)


def enforce_wcag_ink(
    ink_rgb: np.ndarray,
    bg_rgb: np.ndarray,
    min_ratio: float = 4.5,
) -> np.ndarray:
    """Adjust ink lightness toward white or deep charcoal until WCAG contrast is met."""
    ink = np.clip(np.asarray(ink_rgb, dtype=np.float32), 0.0, 1.0).copy()
    bg = np.clip(np.asarray(bg_rgb, dtype=np.float32), 0.0, 1.0)
    if contrast_ratio(ink, bg) >= min_ratio:
        return ink

    bg_lum = relative_luminance(bg)
    target = np.array([0.985, 0.980, 0.970], dtype=np.float32) if bg_lum < 0.36 else np.array([0.07, 0.065, 0.075], dtype=np.float32)
    for alpha in np.linspace(0.15, 1.0, 18):
        cand = (1.0 - alpha) * ink + alpha * target
        if contrast_ratio(cand, bg) >= min_ratio:
            return cand.astype(np.float32)
    return target


def _xywh_to_xyxy(box: np.ndarray) -> Tuple[float, float, float, float]:
    cx, cy, w, h = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    return (cx - w * 0.5, cy - h * 0.5, cx + w * 0.5, cy + h * 0.5)


def _intersection_area(b1: np.ndarray, b2: np.ndarray) -> float:
    x1a, y1a, x2a, y2a = _xywh_to_xyxy(b1)
    x1b, y1b, x2b, y2b = _xywh_to_xyxy(b2)
    iw = max(0.0, min(x2a, x2b) - max(x1a, x1b))
    ih = max(0.0, min(y2a, y2b) - max(y1a, y1b))
    return iw * ih


def _snap_to_grid(val: float, step: float, strength: float = 0.65) -> float:
    snapped = round(val / step) * step
    return val * (1.0 - strength) + snapped * strength


def rectify_design(
    boxes: np.ndarray,
    presence: np.ndarray,
    layer_props: np.ndarray,
    palette: np.ndarray,
    global_style: np.ndarray,
    fmt: str = "ig_post_4x5",
    devanagari_text_ratio: float = 0.5,
    subject_head_box: Optional[np.ndarray] = None,
    presence_thresh: float = 0.42,
) -> Dict[str, np.ndarray]:
    """Rectify raw neural predictions into clean, grid-aligned, WCAG-compliant design parameters.

    Args:
        boxes: [12, 4] float32 (cx, cy, w, h) in [0, 1]
        presence: [12] float32 in [0, 1]
        layer_props: [12, 8] float32
        palette: [6, 3] float32 in [0, 1]
        global_style: [16] float32
    """
    b = np.clip(np.asarray(boxes, dtype=np.float32).copy(), 0.0, 1.0)
    p = np.clip(np.asarray(presence, dtype=np.float32).copy(), 0.0, 1.0)
    lp = np.asarray(layer_props, dtype=np.float32).copy()
    pal = np.clip(np.asarray(palette, dtype=np.float32).copy(), 0.0, 1.0)
    gs = np.asarray(global_style, dtype=np.float32).copy()

    ml, mt, mr, mb = SAFE_MARGINS.get(fmt, SAFE_MARGINS["ig_post_4x5"])
    safe_w = 1.0 - ml - mr
    safe_h = 1.0 - mt - mb

    # 1. Clamp text boxes inside safe margins, add Devanagari vertical headroom, and snap edges to 12-col grid
    deva_pad = 1.12 if devanagari_text_ratio > 0.15 else 1.0
    for idx in TEXT_SLOT_INDICES:
        if p[idx] < presence_thresh:
            continue
        b[idx, 2] = float(np.clip(b[idx, 2], 0.14, safe_w))
        min_h = 0.045 * deva_pad if idx != 2 else 0.095 * deva_pad
        max_h = 0.42 if idx == 2 else 0.22
        b[idx, 3] = float(np.clip(b[idx, 3] * (1.04 if devanagari_text_ratio > 0.15 else 1.0), min_h, max_h))

        # Soft snap horizontal anchor to 12-column grid
        align = float(lp[idx, 0])
        if align < 0.33:  # left-aligned
            left = _snap_to_grid(b[idx, 0] - b[idx, 2] * 0.5, 1.0 / 24.0, 0.55)
            left = float(np.clip(left, ml, 1.0 - mr - b[idx, 2]))
            b[idx, 0] = left + b[idx, 2] * 0.5
        elif align > 0.67:  # right-aligned
            right = _snap_to_grid(b[idx, 0] + b[idx, 2] * 0.5, 1.0 / 24.0, 0.55)
            right = float(np.clip(right, ml + b[idx, 2], 1.0 - mr))
            b[idx, 0] = right - b[idx, 2] * 0.5
        else:  # centered
            b[idx, 0] = _snap_to_grid(b[idx, 0], 1.0 / 12.0, 0.7)
            if abs(b[idx, 0] - 0.5) < 0.055:
                b[idx, 0] = 0.5
            b[idx, 0] = float(np.clip(b[idx, 0], ml + b[idx, 2] * 0.5, 1.0 - mr - b[idx, 2] * 0.5))

        b[idx, 1] = float(np.clip(b[idx, 1], mt + b[idx, 3] * 0.5, 1.0 - mb - b[idx, 3] * 0.5))

    # 2. Resolve text-on-text vertical overlaps deterministically (preserve top-to-bottom reading order)
    active_text = [i for i in TEXT_SLOT_INDICES if p[i] >= presence_thresh]
    active_text.sort(key=lambda i: (b[i, 1], i))
    gap = 0.016 * deva_pad
    for _ in range(4):
        changed = False
        for a_pos in range(len(active_text)):
            for b_pos in range(a_pos + 1, len(active_text)):
                i, j = active_text[a_pos], active_text[b_pos]
                x1i, y1i, x2i, y2i = _xywh_to_xyxy(b[i])
                x1j, y1j, x2j, y2j = _xywh_to_xyxy(b[j])
                h_overlap = min(x2i, x2j) - max(x1i, x1j)
                if h_overlap <= 0.02:
                    continue
                v_overlap = (y2i + gap) - y1j
                if v_overlap > 0.0:
                    # Push lower element down, or pull upper element up if near bottom
                    shift_down = min(v_overlap * 0.7, max(0.0, (1.0 - mb) - y2j))
                    shift_up = min(v_overlap - shift_down, max(0.0, y1i - mt))
                    b[j, 1] += shift_down
                    b[i, 1] -= shift_up
                    # If still overlapping, gently shrink taller box height
                    rem = v_overlap - shift_down - shift_up
                    if rem > 0.002:
                        b[i, 3] = max(0.04, b[i, 3] - rem * 0.45)
                        b[j, 3] = max(0.04, b[j, 3] - rem * 0.45)
                    changed = True
        if not changed:
            break

    # 3. Avoid overlapping subject face/head region if provided and subject is active
    if subject_head_box is not None and p[0] >= presence_thresh:
        head = np.asarray(subject_head_box, dtype=np.float32)
        for idx in active_text:
            inter = _intersection_area(b[idx], head)
            if inter > 0.003:
                # Shift text away from head along the direction with more room
                hx, hy, hw, hh = head
                if b[idx, 1] >= hy:
                    target_y = min(1.0 - mb - b[idx, 3] * 0.5, hy + hh * 0.5 + b[idx, 3] * 0.5 + 0.015)
                    b[idx, 1] = max(b[idx, 1], target_y)
                else:
                    target_y = max(mt + b[idx, 3] * 0.5, hy - hh * 0.5 - b[idx, 3] * 0.5 - 0.015)
                    b[idx, 1] = min(b[idx, 1], target_y)

    # 4. Enforce WCAG AA/AAA contrast on palette ink roles against canvas & surface
    avg_bg = 0.55 * pal[0] + 0.45 * pal[1]
    scrim_active = p[5] >= presence_thresh
    ref_bg = 0.4 * avg_bg + 0.6 * pal[2] if scrim_active else avg_bg

    # Headline ink (role 3): >= 5.5:1 against ref_bg and >= 4.8:1 against avg_bg & bg_primary
    pal[3] = enforce_wcag_ink(pal[3], ref_bg, min_ratio=5.5)
    if contrast_ratio(pal[3], avg_bg) < 4.8:
        pal[3] = enforce_wcag_ink(pal[3], avg_bg, min_ratio=4.8)
    if contrast_ratio(pal[3], pal[0]) < 4.5:
        pal[3] = enforce_wcag_ink(pal[3], pal[0], min_ratio=4.8)
    # Subheadline ink (role 4): >= 4.6:1 against both ref_bg and avg_bg
    pal[4] = enforce_wcag_ink(pal[4], ref_bg, min_ratio=4.6)
    if contrast_ratio(pal[4], avg_bg) < 4.6:
        pal[4] = enforce_wcag_ink(pal[4], avg_bg, min_ratio=4.6)
    # Accent (role 5): ensure visible pop (>= 2.8:1 against bg_primary)
    if contrast_ratio(pal[5], pal[0]) < 2.8:
        pal[5] = enforce_wcag_ink(pal[5], pal[0], min_ratio=3.0)

    # 5. Clamp box coordinates cleanly
    b[:, 2] = np.clip(b[:, 2], 0.02, 1.0)
    b[:, 3] = np.clip(b[:, 3], 0.02, 1.0)
    b[:, 0] = np.clip(b[:, 0], b[:, 2] * 0.5 * 0.2, 1.0 - b[:, 2] * 0.5 * 0.2)
    b[:, 1] = np.clip(b[:, 1], b[:, 3] * 0.5 * 0.2, 1.0 - b[:, 3] * 0.5 * 0.2)

    return {
        "boxes": b,
        "presence": p,
        "layer_props": lp,
        "palette": pal,
        "global_style": gs,
    }
