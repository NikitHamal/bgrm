"""Lightweight SVG renderer for NepCanvas designs (used for QA, CLI export, and visual verification)."""
from __future__ import annotations

from html import escape
from typing import Dict

import numpy as np

from .schema import FORMAT_SIZES, PALETTE_ROLES, rgb01_to_hex


def render_svg(
    rectified: Dict[str, np.ndarray],
    fmt: str = "ig_post_4x5",
    headline: str = "विजया दशमी २०८३",
    subheadline: str = "सुख, शान्ति र समृद्धिको हार्दिक मंगलमय शुभकामना",
    kicker: str = "शुभकामना",
    cta: str = "NEPCANVAS · NEPAL",
    date_meta: str = "२०८३",
) -> str:
    w, h = FORMAT_SIZES.get(fmt, (1080, 1350))
    boxes = rectified["boxes"]
    pres = rectified["presence"]
    props = rectified["layer_props"]
    pal = rectified["palette"]
    gs = rectified["global_style"]

    colors = {role: rgb01_to_hex(tuple(pal[i])) for i, role in enumerate(PALETTE_ROLES)}
    angle = float(gs[0]) * 360.0
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">',
        "<defs>",
        f'<linearGradient id="bgGrad" gradientTransform="rotate({angle:.1f} 0.5 0.5)">',
        f'<stop offset="0%" stop-color="{colors["bg_primary"]}"/>',
        f'<stop offset="100%" stop-color="{colors["bg_secondary"]}"/>',
        "</linearGradient>",
        "</defs>",
        f'<rect width="{w}" height="{h}" fill="url(#bgGrad)"/>',
    ]

    # Decorative glow/shapes (slots 6, 7, 8, 11)
    for idx in (6, 7):
        if pres[idx] >= 0.42:
            cx, cy, bw, bh = boxes[idx]
            rx = bw * w * 0.5 * float(props[idx, 5])
            op = float(props[idx, 4]) * 0.45
            fill = colors["accent"] if idx == 6 else colors["bg_secondary"]
            parts.append(
                f'<rect x="{(cx - bw/2)*w:.1f}" y="{(cy - bh/2)*h:.1f}" width="{bw*w:.1f}" height="{bh*h:.1f}" '
                f'rx="{rx:.1f}" fill="{fill}" fill-opacity="{op:.2f}"/>'
            )

    if pres[11] >= 0.42:
        cx, cy, bw, bh = boxes[11]
        parts.append(
            f'<rect x="{(cx - bw/2)*w:.1f}" y="{(cy - bh/2)*h:.1f}" width="{bw*w:.1f}" height="{bh*h:.1f}" '
            f'rx="{min(w, h)*0.02:.1f}" fill="none" stroke="{colors["accent"]}" stroke-width="2.5" stroke-opacity="{float(props[11,4])*0.5:.2f}"/>'
        )

    if pres[5] >= 0.42:
        cx, cy, bw, bh = boxes[5]
        parts.append(
            f'<rect x="{(cx - bw/2)*w:.1f}" y="{(cy - bh/2)*h:.1f}" width="{bw*w:.1f}" height="{bh*h:.1f}" '
            f'rx="{min(bw*w, bh*h)*0.12:.1f}" fill="{colors["surface"]}" fill-opacity="{float(props[5,4])*0.82:.2f}"/>'
        )

    if pres[8] >= 0.42:
        cx, cy, bw, bh = boxes[8]
        parts.append(
            f'<rect x="{(cx - bw/2)*w:.1f}" y="{(cy - bh/2)*h:.1f}" width="{bw*w:.1f}" height="{max(4.0, bh*h):.1f}" '
            f'rx="4" fill="{colors["accent"]}" fill-opacity="0.9"/>'
        )

    def _text_block(idx: int, txt: str, color: str, weight: int, base_px: float, pill: bool = False):
        if pres[idx] < 0.42 or not txt.strip():
            return
        cx, cy, bw, bh = boxes[idx]
        align = float(props[idx, 0])
        anchor = "start" if align < 0.33 else ("end" if align > 0.67 else "middle")
        tx = (cx - bw * 0.5) * w if anchor == "start" else ((cx + bw * 0.5) * w if anchor == "end" else cx * w)
        ty = cy * h
        if pill:
            parts.append(
                f'<rect x="{(cx - bw/2)*w:.1f}" y="{(cy - bh/2)*h:.1f}" width="{bw*w:.1f}" height="{bh*h:.1f}" '
                f'rx="{bh*h*0.5:.1f}" fill="{colors["accent"]}"/>'
            )
            txt_col = colors["bg_primary"]
        else:
            txt_col = color
        parts.append(
            f'<text x="{tx:.1f}" y="{ty:.1f}" text-anchor="{anchor}" dominant-baseline="central" '
            f'font-family="Noto Sans Devanagari, Poppins, sans-serif" font-weight="{weight}" '
            f'font-size="{base_px:.1f}" fill="{txt_col}">{escape(txt)}</text>'
        )

    _text_block(1, kicker, colors["ink_primary"], 700, min(w, h) * 0.026, pill=True)
    _text_block(2, headline, colors["ink_primary"], 800, min(w, h) * (0.068 + 0.028 * float(props[2, 2])))
    _text_block(3, subheadline, colors["ink_secondary"], 500, min(w, h) * 0.032)
    _text_block(4, cta, colors["ink_primary"], 700, min(w, h) * 0.026, pill=True)
    _text_block(10, date_meta, colors["ink_secondary"], 600, min(w, h) * 0.024)

    parts.append("</svg>")
    return "\n".join(parts)
