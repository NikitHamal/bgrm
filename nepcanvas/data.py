"""Curated Nepali modern graphic design generator & memmap dataset for NepCanvas.

Produces realistic, high-craft synthetic training pairs (subject RGBA cutout + context +
copy stats -> coupled layout, palette, typography, scrim, and modern ornament targets)
grounded in contemporary Nepali & global editorial graphic design systems:
- 12 Nepali occasions (Dashain, Tihar, Holi, Teej, New Year, Lhosar, Buddha Jayanti,
  Sale/Offer, Event/Concert, YouTube Thumbnail, School Notice, Editorial Quote)
- 5 aspect ratios (IG 4:5, IG 1:1, Story 9:16, YouTube 16:9, FB Banner 16:9)
- 8 modern aesthetic moods (modern_minimal, editorial_bold, festive_luxury, kinetic_pop,
  warm_heritage, dark_neon, clean_glass, brutalist_zine)
- Subject-aware color harmonization (extracts dominant hue/temperature from the subject
  cutout and harmonizes background/surface/accent while preserving WCAG AA/AAA contrast)
- Devanagari-aware typographic proportions and non-overlapping 12-column grid compositions
"""
from __future__ import annotations

import colorsys
import math
import os
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from .rectifier import SAFE_MARGINS, contrast_ratio, enforce_wcag_ink
from .schema import (
    FORMATS,
    NUM_GLOBAL_STYLE,
    NUM_LAYER_PROPS,
    NUM_PALETTE_COLORS,
    NUM_SLOTS,
    NUM_TEXT_STATS,
    NUM_VARIATIONS,
    OCCASIONS,
    PALETTE_HARMONIES,
    SCRIPT_MODES,
    STYLE_MOODS,
    SUBJECT_MODES,
    TEXT_DENSITIES,
    encode_text_stats,
    hex_to_rgb01,
)

# Curated modern Nepali & editorial base palettes: (bg1, bg2, surface, ink1, ink2, accent)
OCCASION_PALETTES: Dict[str, List[Tuple[str, str, str, str, str, str]]] = {
    "dashain": [
        ("#2a080c", "#5c1118", "#3d1216", "#fff7eb", "#f0d4b8", "#f4b942"),
        ("#fdf6ec", "#f7e7d2", "#ffffff", "#240a0e", "#5b3237", "#c41e3a"),
        ("#190b0f", "#3a1019", "#2c1318", "#fff9f0", "#e6cbb3", "#e8a838"),
    ],
    "tihar": [
        ("#140d21", "#2b1644", "#221336", "#fff8e7", "#e6d2ff", "#ffb703"),
        ("#1c1008", "#3e220c", "#2d180a", "#fff6e5", "#f5d0a9", "#ff9f1c"),
        ("#0f172a", "#1e1b4b", "#1e293b", "#fefce8", "#cbd5e1", "#f59e0b"),
    ],
    "holi": [
        ("#fff9f5", "#ffeef6", "#ffffff", "#1e1b4b", "#4c1d95", "#ec4899"),
        ("#1a0b2e", "#3b0764", "#2e1065", "#ffffff", "#f5d0fe", "#22d3ee"),
        ("#fefce8", "#fef3c7", "#ffffff", "#1f2937", "#4b5563", "#f43f5e"),
    ],
    "teej": [
        ("#4a0714", "#7f1024", "#5c0c1b", "#fff7ed", "#fecdd3", "#fbbf24"),
        ("#fff5f5", "#ffe4e6", "#ffffff", "#4c0519", "#881337", "#15803d"),
        ("#1f0a0e", "#450a18", "#330b14", "#fffbeb", "#fde68a", "#e11d48"),
    ],
    "new_year": [
        ("#090d16", "#162033", "#111827", "#f8fafc", "#cbd5e1", "#38bdf8"),
        ("#f8fafc", "#e2e8f0", "#ffffff", "#0f172a", "#334155", "#dc2626"),
        ("#171219", "#2c1e30", "#221826", "#faf5ff", "#e9d5ff", "#f59e0b"),
    ],
    "lhosar": [
        ("#0c1c30", "#163559", "#122945", "#f8fafc", "#bae6fd", "#f59e0b"),
        ("#faf6ef", "#efe5d5", "#ffffff", "#1e293b", "#475569", "#dc2626"),
        ("#18141c", "#2d1e2f", "#241926", "#fffbeb", "#fde68a", "#38bdf8"),
    ],
    "buddha_jayanti": [
        ("#fbf8f1", "#f2ead8", "#ffffff", "#1c1917", "#57534e", "#d97706"),
        ("#1c1917", "#292524", "#24201d", "#fafaf9", "#d6d3d1", "#eab308"),
        ("#f5f3ff", "#ede9fe", "#ffffff", "#1e1b4b", "#4c1d95", "#d97706"),
    ],
    "sale_offer": [
        ("#0b0b0f", "#1c1926", "#16161f", "#ffffff", "#d4d4d8", "#ff3b30"),
        ("#fffbeb", "#fef3c7", "#ffffff", "#111827", "#374151", "#e11d48"),
        ("#0f172a", "#1e293b", "#172033", "#f8fafc", "#cbd5e1", "#22c55e"),
    ],
    "event_concert": [
        ("#070812", "#1a1033", "#121326", "#ffffff", "#c4b5fd", "#f43f5e"),
        ("#0a0a0a", "#1f1f24", "#17171c", "#fafafa", "#a1a1aa", "#facc15"),
        ("#09141a", "#102a38", "#0e202b", "#f0f9ff", "#bae6fd", "#fb7185"),
    ],
    "youtube_thumb": [
        ("#0a0e1a", "#1a2442", "#111827", "#ffffff", "#fde047", "#ef4444"),
        ("#18080c", "#3b0d18", "#240a10", "#ffffff", "#fed7aa", "#facc15"),
        ("#091710", "#123524", "#0d2419", "#ffffff", "#bbf7d0", "#22d3ee"),
    ],
    "school_notice": [
        ("#f8fafc", "#e0ecff", "#ffffff", "#0f172a", "#334155", "#1d4ed8"),
        ("#fffaf5", "#ffedd5", "#ffffff", "#1c1917", "#44403c", "#b91c1c"),
        ("#0f172a", "#1e3a5f", "#16263d", "#f8fafc", "#cbd5e1", "#38bdf8"),
    ],
    "editorial_quote": [
        ("#f6f1ea", "#ebe2d5", "#fffdf9", "#1c1917", "#57534e", "#b45309"),
        ("#121212", "#222222", "#1a1a1a", "#f5f5f4", "#a8a29e", "#e11d48"),
        ("#eef2f0", "#dce4e0", "#ffffff", "#14261c", "#3f574a", "#0f766e"),
    ],
}

# Authentic Nepali + Bilingual + English copy samples for realistic text-stat distributions
COPY_BANK: Dict[str, List[Tuple[str, str, str, str]]] = {
    "dashain": [
        ("विजया दशमी २०८३", "सुख, शान्ति र समृद्धिको हार्दिक मंगलमय शुभकामना", "शुभकामना", "नेपाल परिवार"),
        ("बडादशैँको शुभकामना", "नवदुर्गा भवानीले सबैको कल्याण गरून्", "दशैँ विशेष", "२०८३ साल"),
        ("Happy Dashain 2083", "May Goddess Durga bless you with joy & prosperity", "FESTIVE WISHES", "KATHMANDU · NEPAL"),
    ],
    "tihar": [
        ("शुभ दीपावली २०८३", "उज्यालो, खुसी र समृद्धिको हार्दिक शुभकामना", "तिहार विशेष", "दिदीबहिनी र दाजुभाइमा"),
        ("तिहारको झिलिमिली", "लक्ष्मी पूजा र भाइटीकाको मंगलमय शुभकामना", "शुभ तिहार", "२०८३"),
        ("Happy Tihar & Dipawali", "Wishing your home warmth, light, and abundance", "FESTIVAL OF LIGHTS", "CELEBRATE TOGETHER"),
    ],
    "holi": [
        ("फागु पूर्णिमाको शुभकामना", "रङ्ग र खुसीको पर्व होली मंगलमय रहोस्", "शुभ होली", "खुसी बाँडौँ"),
        ("Happy Holi Nepal", "Celebrate colors, joy, and togetherness", "PHAGU PURNIMA", "KATHMANDU · POKHARA"),
    ],
    "teej": [
        ("हरितालिका तीजको शुभकामना", "सुस्वास्थ्य, दीर्घायु र सौभाग्यको कामना", "तीज विशेष", "शुभकामना"),
        ("Happy Teej", "Celebrating grace, strength, and sisterhood", "HARITALIKA TEEJ", "NEPAL"),
    ],
    "new_year": [
        ("नयाँ वर्ष २०८३ को शुभकामना", "नयाँ आशा, नयाँ उर्जा र सफलताको कामना", "नव वर्ष", "शुभकामना"),
        ("Happy New Year 2083", "Fresh starts, bold dreams, and brighter days", "NAYA BARSHA", "2083 BS"),
    ],
    "lhosar": [
        ("ल्होसारको हार्दिक शुभकामना", "सुख, शान्ति र प्रगतिको मंगलमय कामना", "शुभ ल्होसार", "तामाङ / गुरुङ / शेर्पा"),
        ("Tashi Delek · Happy Lhosar", "Peace, harmony, and prosperity in the new year", "LHOSAR", "NEPAL"),
    ],
    "buddha_jayanti": [
        ("बुद्ध जयन्तीको शुभकामना", "शान्ति, करुणा र अहिंसाको सन्देश फैलियोस्", "२५७० औँ बुद्ध जयन्ती", "लुम्बिनी, नेपाल"),
        ("Buddha Jayanti", "Peace comes from within — walk in compassion", "LUMBINI · NEPAL", "MAY PEACE PREVAIL"),
    ],
    "sale_offer": [
        ("दशैँ महाअफर ५०% छुट", "सीमित अवधिका लागि सम्पूर्ण सामानमा विशेष छुट", "MEGA SALE", "आजै अर्डर गर्नुहोस्"),
        ("FLAT 40% OFF", "Festive drop across Kathmandu & nationwide delivery", "LIMITED OFFER", "SHOP NOW · DM TO ORDER"),
    ],
    "event_concert": [
        ("काठमाडौँ लाइभ कन्सर्ट", "साँझ ६ बजे · पाटन दरबार स्क्वायर, ललितपुर", "LIVE MUSIC", "टिकट खुला छ"),
        ("HIMALAYAN DESIGN SUMMIT", "Saturday 10 AM · Patan Museum Courtyard", "FREE ENTRY", "REGISTER NOW"),
    ],
    "youtube_thumb": [
        ("नेपालको सबैभन्दा सानो AI!", "मोबाइलमै चल्ने ५ MB मोडेल", "NEW TECH", "हेर्नुहोस्"),
        ("I BUILT A 5MB AI IN NEPAL", "Runs offline on any phone — no cloud!", "DEEP DIVE", "FULL TUTORIAL"),
    ],
    "school_notice": [
        ("नयाँ भर्ना खुल्यो २०८३", "कक्षा १ देखि १० सम्म छात्रवृत्ति सुविधा सहित", "भर्ना सूचना", "सम्पर्क: ०१-५५२१०००"),
        ("ADMISSIONS OPEN 2083", "Modern STEM labs, Montessori & Scholarship Program", "NOTICE", "APPLY BEFORE CHAITRA 30"),
    ],
    "editorial_quote": [
        ("सिर्जनात्मकता नै भविष्य हो", "सरल डिजाइन, स्पष्ट सन्देश र बलियो पहिचान", "विचार", "नेपक्यान्भास"),
        ("Good design is honest.", "Less noise, stronger hierarchy, intentional space.", "DESIGN NOTE", "STUDIO NEPAL"),
    ],
}


def _jitter_color(rgb: np.ndarray, rng: np.random.Generator, h_jit: float = 0.03, s_jit: float = 0.08, v_jit: float = 0.06) -> np.ndarray:
    h, s, v = colorsys.rgb_to_hsv(float(rgb[0]), float(rgb[1]), float(rgb[2]))
    h = (h + float(rng.uniform(-h_jit, h_jit))) % 1.0
    s = float(np.clip(s + rng.uniform(-s_jit, s_jit), 0.0, 1.0))
    v = float(np.clip(v + rng.uniform(-v_jit, v_jit), 0.02, 1.0))
    return np.array(colorsys.hsv_to_rgb(h, s, v), dtype=np.float32)


def _synthesize_subject_cutout(
    rng: np.random.Generator,
    subject_mode: str,
    size: int = 128,
) -> Tuple[np.ndarray, Tuple[float, float, float, float], np.ndarray]:
    """Generate a realistic synthetic subject RGBA cutout [4, size, size] + bbox + dominant RGB.

    Simulates portrait/product silhouettes (head + shoulders or product card) with varied
    clothing/object colors, soft alpha edges, and realistic lighting gradients.
    """
    rgba = np.zeros((4, size, size), dtype=np.float32)
    if subject_mode == "none":
        return rgba, (0.5, 0.5, 0.0, 0.0), np.array([0.5, 0.5, 0.5], dtype=np.float32)

    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / float(size)
    dom_h = float(rng.uniform(0.0, 1.0))
    dom_s = float(rng.uniform(0.28, 0.85))
    dom_v = float(rng.uniform(0.28, 0.88))
    dom_rgb = np.array(colorsys.hsv_to_rgb(dom_h, dom_s, dom_v), dtype=np.float32)
    skin_rgb = np.array(
        colorsys.hsv_to_rgb(
            float(rng.uniform(0.045, 0.085)),
            float(rng.uniform(0.28, 0.52)),
            float(rng.uniform(0.55, 0.85)),
        ),
        dtype=np.float32,
    )

    if subject_mode == "full_bleed_photo":
        # Rich photo gradient + focal subject blob
        grad = (0.65 + 0.35 * np.sin(xx * 3.1 + rng.uniform(0, 6.28))) * (0.7 + 0.3 * (1.0 - yy))
        for c in range(3):
            rgba[c] = np.clip(dom_rgb[c] * grad + rng.normal(0, 0.02, (size, size)), 0.0, 1.0)
        rgba[3] = 1.0
        # Focal subject center inside photo
        fx = float(rng.uniform(0.32, 0.68))
        fy = float(rng.uniform(0.30, 0.55))
        head_r = float(rng.uniform(0.11, 0.17))
        d_head = np.sqrt(((xx - fx) / head_r) ** 2 + ((yy - fy) / (head_r * 1.2)) ** 2)
        m_head = np.clip(1.0 - (d_head - 0.85) * 6.0, 0.0, 1.0)
        for c in range(3):
            rgba[c] = rgba[c] * (1.0 - m_head) + skin_rgb[c] * m_head
        return rgba, (fx, fy, head_r * 2.4, head_r * 3.0), dom_rgb

    # Portrait cutout: head + torso silhouette with soft alpha edge
    cx = float(rng.uniform(0.35, 0.65))
    head_y = float(rng.uniform(0.22, 0.38))
    head_rx = float(rng.uniform(0.11, 0.16))
    head_ry = head_rx * float(rng.uniform(1.15, 1.32))
    torso_rx = head_rx * float(rng.uniform(1.9, 2.5))
    torso_ry = head_ry * float(rng.uniform(2.0, 2.8))
    torso_y = head_y + head_ry * 1.9

    d_head = np.sqrt(((xx - cx) / head_rx) ** 2 + ((yy - head_y) / head_ry) ** 2)
    d_torso = np.sqrt(((xx - cx) / torso_rx) ** 2 + ((yy - torso_y) / torso_ry) ** 2)
    m_head = np.clip(1.0 - (d_head - 0.92) * 8.0, 0.0, 1.0)
    m_torso = np.clip(1.0 - (d_torso - 0.92) * 8.0, 0.0, 1.0)
    alpha = np.maximum(m_head, m_torso)

    shade = 0.78 + 0.25 * (1.0 - np.abs(xx - cx) * 2.0)
    for c in range(3):
        col = np.where(m_head > m_torso * 0.8, skin_rgb[c], dom_rgb[c]) * shade
        rgba[c] = np.clip(col * alpha, 0.0, 1.0)
    rgba[3] = alpha.astype(np.float32)

    ys, xs = np.where(alpha > 0.25)
    if len(xs) > 0:
        x1, x2 = xs.min() / size, xs.max() / size
        y1, y2 = ys.min() / size, ys.max() / size
        bbox = ((x1 + x2) * 0.5, (y1 + y2) * 0.5, x2 - x1, y2 - y1)
    else:
        bbox = (cx, 0.55, torso_rx * 2.0, 0.65)
    return rgba, bbox, dom_rgb


# Google Material 3 Expressive tonal palettes: (bg1, bg2, surface, ink1, ink2, accent)
M3_EXPRESSIVE_PALETTES: List[Tuple[str, str, str, str, str, str]] = [
    ("#fff8f6", "#ffdadb", "#ffffff", "#2c1517", "#5c3f42", "#b3002f"),  # Nepal Crimson M3 Expressive
    ("#f6f2ff", "#e9ddff", "#ffffff", "#1e1633", "#4c3e6b", "#6750a4"),  # Vibrant Violet M3 Expressive
    ("#f2faf4", "#c8f0d4", "#ffffff", "#0b2917", "#2d523a", "#006d3b"),  # Botanical Emerald M3
    ("#fff7ec", "#ffdfb3", "#ffffff", "#2c1a04", "#5c3f1d", "#c75b00"),  # Marigold Tihar M3 Expressive
    ("#16111d", "#261c33", "#20172b", "#f4ecff", "#d4c3eb", "#d0bcff"),  # Dark Tonal Violet M3
    ("#171012", "#2e171c", "#241317", "#ffecec", "#e8c5c8", "#ff8996"),  # Dark Crimson Expressive M3
]

# Anthropic-style editorial warmth palettes: parchment/linen/stone + terracotta/charcoal + generous air
ANTHROPIC_EDITORIAL_PALETTES: List[Tuple[str, str, str, str, str, str]] = [
    ("#f4efe6", "#eae2d4", "#faf7f2", "#191816", "#57534e", "#c96442"),  # Classic Warm Linen & Terracotta
    ("#f7f4ee", "#ede7dc", "#ffffff", "#1c1917", "#5c5750", "#b85435"),  # Editorial Paper & Clay
    ("#eef1ec", "#e2e7df", "#f9faf8", "#18201b", "#4b574f", "#c96442"),  # Warm Sage & Terracotta
    ("#191816", "#23211e", "#201e1b", "#f5f1e8", "#b8b0a2", "#d97757"),  # Warm Charcoal & Clay
    ("#f5f0ea", "#e8dfd5", "#fcfaf7", "#1f1c1a", "#635b54", "#8c3b2b"),  # Deep Brick Editorial
]


def _harmonize_palette(
    base_hex: Tuple[str, str, str, str, str, str],
    mood: str,
    harmony: str,
    subject_rgb: np.ndarray,
    has_subject: bool,
    var_i: int,
    rng: np.random.Generator,
) -> np.ndarray:
    if mood == "anthropic_editorial" or harmony == "warm_editorial":
        chosen = ANTHROPIC_EDITORIAL_PALETTES[var_i % len(ANTHROPIC_EDITORIAL_PALETTES)]
        pal = np.array([hex_to_rgb01(h) for h in chosen], dtype=np.float32)
        for i in range(6):
            pal[i] = _jitter_color(pal[i], rng, h_jit=0.008, s_jit=0.02, v_jit=0.015)
    elif mood == "m3_expressive" or harmony == "m3_tonal_expressive":
        chosen = M3_EXPRESSIVE_PALETTES[var_i % len(M3_EXPRESSIVE_PALETTES)]
        pal = np.array([hex_to_rgb01(h) for h in chosen], dtype=np.float32)
        for i in range(6):
            pal[i] = _jitter_color(pal[i], rng, h_jit=0.012, s_jit=0.025, v_jit=0.02)
    else:
        pal = np.array([hex_to_rgb01(h) for h in base_hex], dtype=np.float32)
        for i in range(6):
            pal[i] = _jitter_color(pal[i], rng, h_jit=0.012, s_jit=0.03, v_jit=0.02)

    # Mood overrides
    if mood in ("dark_neon", "festive_luxury") or harmony == "dark_luxury":
        for idx in (0, 1):
            h, s, v = colorsys.rgb_to_hsv(*pal[idx])
            pal[idx] = np.array(colorsys.hsv_to_rgb(h, max(s, 0.32), min(v, 0.16 + 0.06 * idx)), dtype=np.float32)
        pal[2] = np.clip(pal[0] * 1.35 + 0.04, 0.0, 1.0)
        pal[3] = np.array([0.985, 0.975, 0.960], dtype=np.float32)
        pal[4] = np.array([0.84, 0.82, 0.85], dtype=np.float32)
    elif mood in ("modern_minimal", "clean_glass") or harmony == "light_airy":
        if harmony == "light_airy" or (var_i % 3 != 0):
            h, s, _ = colorsys.rgb_to_hsv(*pal[0])
            pal[0] = np.array(colorsys.hsv_to_rgb(h, min(s, 0.12), float(rng.uniform(0.95, 0.985))), dtype=np.float32)
            pal[1] = np.array(colorsys.hsv_to_rgb((h + 0.03) % 1.0, min(s, 0.18), float(rng.uniform(0.90, 0.94))), dtype=np.float32)
            pal[2] = np.array([1.0, 1.0, 1.0], dtype=np.float32)
            pal[3] = np.array([0.08, 0.08, 0.10], dtype=np.float32)
            pal[4] = np.array([0.28, 0.27, 0.30], dtype=np.float32)

    # Couple accent/bg subtly to subject cutout when auto_harmonize is active
    if has_subject and harmony == "auto_harmonize":
        sh, ss, sv = colorsys.rgb_to_hsv(*subject_rgb)
        shift = (0.08, 0.50, 0.58)[var_i % 3]
        comp_h = (sh + shift) % 1.0
        subj_accent = np.array(colorsys.hsv_to_rgb(comp_h, max(0.55, ss), max(0.68, sv)), dtype=np.float32)
        blend = 0.25 if mood == "anthropic_editorial" else 0.45
        pal[5] = (1.0 - blend) * pal[5] + blend * subj_accent

    # Guarantee WCAG contrast on ground truth
    avg_bg = 0.55 * pal[0] + 0.45 * pal[1]
    pal[3] = enforce_wcag_ink(pal[3], avg_bg, min_ratio=6.0)
    pal[4] = enforce_wcag_ink(pal[4], avg_bg, min_ratio=4.8)
    if contrast_ratio(pal[5], pal[0]) < 2.8:
        pal[5] = enforce_wcag_ink(pal[5], pal[0], min_ratio=3.2)
    return pal


def _choose_archetype(fmt: str, subject_mode: str, occasion: str, variation_id: int) -> str:
    """Deterministic yet diverse composition archetype driven by format, subject, occasion, and variation."""
    is_wide = fmt in ("yt_thumb_16x9", "fb_banner_16x9")
    is_tall = fmt == "story_9x16"

    if occasion == "youtube_thumb" and subject_mode != "none":
        return ["thumb_left_text_right_subj", "thumb_right_text_left_subj", "thumb_bold_bottom"][variation_id % 3]
    if subject_mode == "portrait_cutout":
        if is_wide:
            return ["split_left_text_right_subj", "split_right_text_left_subj", "card_left_subj_right"][variation_id % 3]
        if is_tall:
            return ["story_top_text_bottom_subj", "story_hero_center_bottom_card", "story_editorial_split"][variation_id % 3]
        return [
            "poster_bottom_subj_top_text",
            "poster_right_subj_left_text",
            "poster_center_subj_bottom_scrim",
            "poster_left_subj_right_text",
        ][variation_id % 4]
    if subject_mode == "full_bleed_photo":
        return [
            "photo_bottom_scrim_editorial",
            "photo_top_scrim_bold",
            "photo_glass_card_center",
            "photo_left_gradient_split",
        ][variation_id % 4]
    # Pure typographic / graphic poster
    if is_wide:
        return ["typo_wide_left_editorial", "typo_wide_centered_hero", "typo_wide_asymmetric"][variation_id % 3]
    return [
        "typo_centered_luxury",
        "typo_left_swiss_grid",
        "typo_editorial_frame",
        "typo_asymmetric_poster",
    ][variation_id % 4]


def synthesize_sample(rng: np.random.Generator, img_size: int = 128) -> Dict[str, np.ndarray]:
    """Generate one complete, high-craft Nepali design training example."""
    occ_i = int(rng.integers(0, len(OCCASIONS)))
    fmt_i = int(rng.integers(0, len(FORMATS)))
    mood_i = int(rng.integers(0, len(STYLE_MOODS)))
    script_i = int(rng.integers(0, len(SCRIPT_MODES)))
    subj_i = int(rng.integers(0, len(SUBJECT_MODES)))
    dens_i = int(rng.integers(0, len(TEXT_DENSITIES)))
    harm_i = int(rng.integers(0, len(PALETTE_HARMONIES)))
    var_i = int(rng.integers(0, NUM_VARIATIONS))

    occasion = OCCASIONS[occ_i]
    fmt = FORMATS[fmt_i]
    mood = STYLE_MOODS[mood_i]
    script = SCRIPT_MODES[script_i]
    subj_mode = SUBJECT_MODES[subj_i]
    density = TEXT_DENSITIES[dens_i]
    harmony = PALETTE_HARMONIES[harm_i]

    # Pick matching copy
    copies = COPY_BANK[occasion]
    headline, subheadline, kicker, cta = copies[int(rng.integers(0, len(copies)))]
    if script == "latin" and any(0x0900 <= ord(c) <= 0x097F for c in headline):
        # Use English copy if available
        en_copies = [c for c in copies if not any(0x0900 <= ord(ch) <= 0x097F for ch in c[0])]
        if en_copies:
            headline, subheadline, kicker, cta = en_copies[0]
    if density == "punchy_short":
        subheadline = subheadline[:36]

    subject_rgba, subj_bbox, subj_rgb = _synthesize_subject_cutout(rng, subj_mode, size=img_size)
    text_stats = np.array(
        encode_text_stats(headline, subheadline, kicker, cta, subj_bbox),
        dtype=np.float32,
    )

    base_pals = OCCASION_PALETTES[occasion]
    base_pal = base_pals[var_i % len(base_pals)]
    palette = _harmonize_palette(base_pal, mood, harmony, subj_rgb, subj_mode != "none", var_i, rng)

    boxes = np.zeros((NUM_SLOTS, 4), dtype=np.float32)
    presence = np.zeros((NUM_SLOTS,), dtype=np.float32)
    props = np.zeros((NUM_SLOTS, NUM_LAYER_PROPS), dtype=np.float32)
    # Default neutral props: align=0.5, z=0.5, font_scale=0.5, weight=0.6, opacity=1.0, radius=0.15, rot=0.5 (0 deg), color_role=0.5
    props[:, :] = np.array([0.5, 0.5, 0.5, 0.6, 1.0, 0.15, 0.5, 0.5], dtype=np.float32)

    ml, mt, mr, mb = SAFE_MARGINS[fmt]
    safe_w = 1.0 - ml - mr
    deva_boost = 1.10 if text_stats[2] > 0.2 else 1.0
    arch = _choose_archetype(fmt, subj_mode, occasion, var_i)

    def _set_slot(
        idx: int,
        cx: float,
        cy: float,
        w: float,
        h: float,
        align: float = 0.5,
        z: float = 0.5,
        fscale: float = 0.5,
        fweight: float = 0.6,
        opacity: float = 1.0,
        radius: float = 0.12,
        rot: float = 0.5,
        crole: float = 0.5,
        jitter: float = 0.012,
    ):
        boxes[idx] = np.clip(
            [
                cx + float(rng.uniform(-jitter, jitter)),
                cy + float(rng.uniform(-jitter, jitter)),
                w + float(rng.uniform(-jitter * 0.7, jitter * 0.7)),
                h + float(rng.uniform(-jitter * 0.5, jitter * 0.5)),
            ],
            0.03,
            0.98,
        )
        presence[idx] = 1.0
        props[idx] = np.clip([align, z, fscale, fweight, opacity, radius, rot, crole], 0.0, 1.0)

    # ---- Layout Archetype Synthesis ----
    if arch in ("split_left_text_right_subj", "thumb_left_text_right_subj", "poster_right_subj_left_text", "card_left_subj_right"):
        _set_slot(0, 0.73, 0.56, 0.50, 0.84, align=0.5, z=0.45, opacity=1.0, crole=0.5)
        tx = ml + 0.25
        tw = 0.46
        _set_slot(1, tx - 0.07, mt + 0.08, 0.28, 0.055 * deva_boost, align=0.0, z=0.80, fscale=0.35, fweight=0.75, radius=0.85, crole=0.95)
        _set_slot(2, tx, 0.40, tw, 0.24 * deva_boost, align=0.0, z=0.85, fscale=0.88 if "thumb" in arch else 0.76, fweight=0.95, crole=0.60)
        if density != "punchy_short":
            _set_slot(3, tx, 0.63, tw, 0.11 * deva_boost, align=0.0, z=0.82, fscale=0.45, fweight=0.45, crole=0.78)
        _set_slot(4, tx - 0.04, 1.0 - mb - 0.07, 0.34, 0.065, align=0.0, z=0.88, fscale=0.38, fweight=0.75, radius=0.85, crole=0.95)
        if arch == "card_left_subj_right":
            _set_slot(5, tx, 0.50, tw + 0.06, 0.80, z=0.35, opacity=0.82, radius=0.22, crole=0.40)

    elif arch in ("split_right_text_left_subj", "thumb_right_text_left_subj", "poster_left_subj_right_text"):
        _set_slot(0, 0.27, 0.56, 0.50, 0.84, align=0.5, z=0.45, opacity=1.0, crole=0.5)
        tx = 1.0 - mr - 0.24
        tw = 0.46
        _set_slot(1, tx + 0.06, mt + 0.08, 0.28, 0.055 * deva_boost, align=1.0, z=0.80, fscale=0.35, fweight=0.75, radius=0.85, crole=0.95)
        _set_slot(2, tx, 0.40, tw, 0.24 * deva_boost, align=1.0, z=0.85, fscale=0.88 if "thumb" in arch else 0.76, fweight=0.95, crole=0.60)
        if density != "punchy_short":
            _set_slot(3, tx, 0.63, tw, 0.11 * deva_boost, align=1.0, z=0.82, fscale=0.45, fweight=0.45, crole=0.78)
        _set_slot(4, tx + 0.04, 1.0 - mb - 0.07, 0.34, 0.065, align=1.0, z=0.88, fscale=0.38, fweight=0.75, radius=0.85, crole=0.95)

    elif arch in ("poster_bottom_subj_top_text", "story_top_text_bottom_subj"):
        _set_slot(0, 0.50, 0.72, 0.76, 0.54, align=0.5, z=0.50, opacity=1.0)
        _set_slot(1, 0.50, mt + 0.045, 0.38, 0.05 * deva_boost, align=0.5, z=0.82, fscale=0.34, fweight=0.72, radius=0.90, crole=0.95)
        _set_slot(2, 0.50, mt + 0.19, safe_w * 0.92, 0.18 * deva_boost, align=0.5, z=0.88, fscale=0.80, fweight=0.92, crole=0.60)
        if density != "punchy_short":
            _set_slot(3, 0.50, mt + 0.34, safe_w * 0.82, 0.09 * deva_boost, align=0.5, z=0.84, fscale=0.42, fweight=0.45, crole=0.78)
        _set_slot(4, 0.50, 1.0 - mb - 0.045, 0.44, 0.058, align=0.5, z=0.92, fscale=0.36, fweight=0.75, radius=0.90, crole=0.95)
        _set_slot(5, 0.50, 1.0 - mb - 0.05, safe_w * 0.96, 0.13, z=0.75, opacity=0.72, radius=0.20, crole=0.40)

    elif arch in ("poster_center_subj_bottom_scrim", "story_hero_center_bottom_card", "thumb_bold_bottom", "photo_bottom_scrim_editorial"):
        if subj_mode == "full_bleed_photo":
            _set_slot(0, 0.50, 0.50, 1.0, 1.0, z=0.10, opacity=1.0, jitter=0.0)
        else:
            _set_slot(0, 0.50, 0.42, 0.72, 0.66, z=0.42, opacity=1.0)
        _set_slot(5, 0.50, 0.80, 0.96, 0.38, z=0.62, opacity=0.86, radius=0.18, crole=0.40)
        _set_slot(1, 0.50, mt + 0.045, 0.36, 0.05 * deva_boost, align=0.5, z=0.85, fscale=0.34, fweight=0.75, radius=0.90, crole=0.95)
        _set_slot(2, 0.50, 0.71, safe_w * 0.90, 0.15 * deva_boost, align=0.5, z=0.88, fscale=0.82, fweight=0.94, crole=0.60)
        if density != "punchy_short":
            _set_slot(3, 0.50, 0.83, safe_w * 0.82, 0.075 * deva_boost, align=0.5, z=0.85, fscale=0.40, fweight=0.45, crole=0.78)
        _set_slot(4, 0.50, 1.0 - mb - 0.035, 0.42, 0.052, align=0.5, z=0.90, fscale=0.34, fweight=0.72, radius=0.90, crole=0.95)

    elif arch in ("photo_top_scrim_bold", "photo_glass_card_center", "photo_left_gradient_split", "story_editorial_split"):
        if subj_mode == "full_bleed_photo":
            _set_slot(0, 0.50, 0.50, 1.0, 1.0, z=0.10, opacity=1.0, jitter=0.0)
        else:
            _set_slot(0, 0.56, 0.62, 0.72, 0.62, z=0.40, opacity=1.0)
        if arch == "photo_glass_card_center":
            _set_slot(5, 0.50, 0.52, safe_w * 0.92, 0.52, z=0.60, opacity=0.78, radius=0.28, crole=0.40)
            _set_slot(1, 0.50, 0.33, 0.36, 0.052 * deva_boost, align=0.5, z=0.85, fscale=0.35, fweight=0.75, radius=0.90, crole=0.95)
            _set_slot(2, 0.50, 0.48, safe_w * 0.80, 0.17 * deva_boost, align=0.5, z=0.88, fscale=0.78, fweight=0.90, crole=0.60)
            _set_slot(3, 0.50, 0.62, safe_w * 0.76, 0.09 * deva_boost, align=0.5, z=0.85, fscale=0.42, fweight=0.45, crole=0.78)
            _set_slot(4, 0.50, 0.72, 0.38, 0.055, align=0.5, z=0.90, fscale=0.36, fweight=0.75, radius=0.90, crole=0.95)
        else:
            _set_slot(5, 0.32, 0.50, 0.62, 0.94, z=0.55, opacity=0.78, radius=0.08, crole=0.40)
            tx = ml + 0.26
            tw = 0.50
            _set_slot(1, tx - 0.08, mt + 0.08, 0.30, 0.052 * deva_boost, align=0.0, z=0.85, fscale=0.35, fweight=0.75, radius=0.90, crole=0.95)
            _set_slot(2, tx, 0.38, tw, 0.22 * deva_boost, align=0.0, z=0.88, fscale=0.80, fweight=0.92, crole=0.60)
            _set_slot(3, tx, 0.58, tw, 0.11 * deva_boost, align=0.0, z=0.85, fscale=0.42, fweight=0.45, crole=0.78)
            _set_slot(4, tx - 0.04, 1.0 - mb - 0.07, 0.36, 0.06, align=0.0, z=0.90, fscale=0.36, fweight=0.75, radius=0.90, crole=0.95)

    elif arch in ("typo_left_swiss_grid", "typo_wide_left_editorial", "typo_asymmetric_poster", "typo_wide_asymmetric"):
        tx = ml + safe_w * 0.42
        tw = safe_w * 0.84
        _set_slot(1, ml + 0.16, mt + 0.07, 0.32, 0.052 * deva_boost, align=0.0, z=0.84, fscale=0.34, fweight=0.75, radius=0.88, crole=0.95)
        _set_slot(2, tx, 0.39, tw, 0.24 * deva_boost, align=0.0, z=0.88, fscale=0.85, fweight=0.92, crole=0.60)
        _set_slot(3, tx - 0.04, 0.61, tw * 0.88, 0.12 * deva_boost, align=0.0, z=0.84, fscale=0.44, fweight=0.45, crole=0.78)
        _set_slot(4, ml + 0.20, 1.0 - mb - 0.065, 0.40, 0.06, align=0.0, z=0.90, fscale=0.36, fweight=0.75, radius=0.88, crole=0.95)

    else:
        # Centered modern luxury / editorial frame
        _set_slot(1, 0.50, mt + 0.09, 0.38, 0.052 * deva_boost, align=0.5, z=0.84, fscale=0.35, fweight=0.72, radius=0.90, crole=0.95)
        _set_slot(2, 0.50, 0.43, safe_w * 0.88, 0.22 * deva_boost, align=0.5, z=0.88, fscale=0.82, fweight=0.90, crole=0.60)
        _set_slot(3, 0.50, 0.63, safe_w * 0.78, 0.11 * deva_boost, align=0.5, z=0.84, fscale=0.44, fweight=0.45, crole=0.78)
        _set_slot(4, 0.50, 1.0 - mb - 0.07, 0.44, 0.06, align=0.5, z=0.90, fscale=0.36, fweight=0.72, radius=0.90, crole=0.95)

    # ---- Decorative Geometric Accents, Brand Mark, Date Meta & Subtle Frame ----
    # Accent shape 1 (glow orb / arch / gradient blob)
    _set_slot(
        6,
        float(rng.choice([0.15, 0.82, 0.50])),
        float(rng.choice([0.18, 0.78, 0.45])),
        float(rng.uniform(0.32, 0.62)),
        float(rng.uniform(0.32, 0.62)),
        z=0.18,
        opacity=float(rng.uniform(0.18, 0.42)),
        radius=float(rng.choice([1.0, 0.35, 0.15])),
        rot=float(rng.uniform(0.35, 0.65)),
        crole=0.95,
    )
    # Accent shape 2 (subtle geometric pill / line / arch)
    if rng.random() < 0.78:
        _set_slot(
            7,
            float(rng.choice([0.84, 0.16])),
            float(rng.choice([0.20, 0.82])),
            float(rng.uniform(0.18, 0.36)),
            float(rng.uniform(0.18, 0.36)),
            z=0.22,
            opacity=float(rng.uniform(0.14, 0.35)),
            radius=float(rng.choice([1.0, 0.25])),
            rot=float(rng.uniform(0.25, 0.75)),
            crole=0.20,
        )
    # Accent shape 3 (thin editorial rule under headline or accent bar)
    if mood in ("modern_minimal", "editorial_bold", "festive_luxury", "warm_heritage"):
        _set_slot(
            8,
            float(boxes[2, 0]),
            float(np.clip(boxes[2, 1] + boxes[2, 3] * 0.5 + 0.018, mt + 0.05, 1.0 - mb - 0.05)),
            float(min(0.26, boxes[2, 2] * 0.45)),
            0.012,
            z=0.78,
            opacity=0.88,
            radius=1.0,
            crole=0.95,
            jitter=0.004,
        )
    # Brand logo mark (top corner)
    if density != "punchy_short":
        lx = 1.0 - mr - 0.06 if props[1, 0] < 0.4 else ml + 0.06
        _set_slot(9, lx, mt + 0.04, 0.10, 0.05, z=0.90, opacity=0.9, radius=0.45, crole=0.60, jitter=0.005)
    # Date / location meta (info_rich or event/school)
    if density == "info_rich" or occasion in ("event_concert", "school_notice"):
        mx = 1.0 - mr - 0.16 if props[4, 0] < 0.4 else ml + 0.16
        _set_slot(10, mx, 1.0 - mb - 0.065, 0.28, 0.048 * deva_boost, align=1.0 if props[4, 0] < 0.4 else 0.0, z=0.88, fscale=0.30, fweight=0.55, crole=0.78, jitter=0.006)
    # Mood-specific signature surfaces & structural framing
    if mood == "m3_expressive":
        # Material 3 Expressive: elevated tonal squircle card + playful pill shapes + bold expressive display
        if presence[5] < 0.5:
            _set_slot(5, 0.50, 0.52, safe_w * 0.94, 0.72, z=0.30, opacity=0.92, radius=0.36, crole=0.40, jitter=0.008)
        props[1, 5] = 1.0  # full pill badge
        props[4, 5] = 1.0  # full pill CTA
        props[2, 2] = max(float(props[2, 2]), 0.86)  # bold expressive display scale
        props[2, 3] = 0.96
    elif mood == "anthropic_editorial":
        # Anthropic Editorial Warmth: generous breathing room, crisp hairline frame, serif display, terracotta rule
        _set_slot(11, 0.50, 0.50, 1.0 - ml * 1.15, 1.0 - mt * 1.15, z=0.28, opacity=0.38, radius=0.04, crole=0.95, jitter=0.002)
        _set_slot(
            8,
            float(boxes[2, 0] - (boxes[2, 2] * 0.35 if props[2, 0] < 0.33 else 0.0)),
            float(np.clip(boxes[2, 1] + boxes[2, 3] * 0.5 + 0.022, mt + 0.05, 1.0 - mb - 0.05)),
            0.16,
            0.008,
            z=0.78,
            opacity=0.92,
            radius=0.5,
            crole=0.95,
            jitter=0.003,
        )
        # Editorial restraint: soften giant blobs
        props[6, 4] = min(float(props[6, 4]), 0.14)
        presence[7] = 0.0

    # Subtle modern frame ornament (festive / heritage / editorial)
    if presence[11] < 0.5 and (mood in ("festive_luxury", "warm_heritage", "editorial_bold") or occasion in ("dashain", "tihar", "teej", "buddha_jayanti", "lhosar")):
        _set_slot(11, 0.50, 0.50, 1.0 - ml * 1.1, 1.0 - mt * 1.1, z=0.28, opacity=float(rng.uniform(0.22, 0.48)), radius=0.06, crole=0.95, jitter=0.003)

    # ---- Global Style Vector [16] ----
    is_festive = occasion in ("dashain", "tihar", "holi", "teej", "lhosar", "buddha_jayanti")
    motif_map = {
        "dashain": 0.20,        # geometric mandala halo
        "tihar": 0.40,          # warm diya bokeh & starburst
        "holi": 0.60,           # organic pigment mesh
        "teej": 0.25,           # fine filigree arch
        "lhosar": 0.35,         # prayer-flag / mountain ridge line
        "buddha_jayanti": 0.30, # minimal lotus / concentric halo
    }
    motif_family = 0.10 if mood == "m3_expressive" else (0.05 if mood == "anthropic_editorial" else motif_map.get(occasion, 0.80))
    use_serif = mood in ("anthropic_editorial", "festive_luxury", "warm_heritage")
    global_style = np.array(
        [
            float(rng.uniform(0.0, 1.0)),                                          # 0: gradient_angle
            0.15 if mood == "anthropic_editorial" else float(rng.choice([0.15, 0.50, 0.85])),  # 1: gradient_type
            0.28 if mood in ("anthropic_editorial", "warm_heritage", "brutalist_zine") else 0.06,  # 2: grain_amount
            0.35 if mood in ("dark_neon", "festive_luxury") else 0.08,             # 3: vignette_strength
            0.85 if mood == "anthropic_editorial" else (0.75 if presence[11] > 0.5 else 0.15),  # 4: border_style
            motif_family,                                                          # 5: motif_family
            0.38 if (is_festive or mood == "m3_expressive") else (0.10 if mood == "anthropic_editorial" else 0.18),  # 6: motif_opacity
            0.88 if use_serif else 0.18,                                           # 7: headline_font_family (serif vs sans)
            0.22,                                                                  # 8: body_font_family (clean sans)
            0.72 if mood in ("kinetic_pop", "dark_neon") else (0.12 if mood == "anthropic_editorial" else 0.36),  # 9: shadow_depth
            0.75 if mood in ("dark_neon", "tihar") else 0.18,                      # 10: glow_intensity
            0.82 if mood == "clean_glass" else (0.45 if mood == "m3_expressive" else 0.12),  # 11: glass_blur / tonal_elevation
            0.82 if mood == "anthropic_editorial" else (0.75 if occasion in ("dashain", "tihar", "teej") else 0.35),  # 12: color_temperature
            0.90 if mood == "anthropic_editorial" else (0.78 if mood == "modern_minimal" else 0.45),  # 13: negative_space_bias
            0.55 if script == "latin" else 0.30,                                   # 14: text_tracking (Devanagari stays tight)
            0.72 if (text_stats[2] > 0.2 or mood == "anthropic_editorial") else 0.48,  # 15: line_height_bias
        ],
        dtype=np.float32,
    )
    global_style = np.clip(global_style + rng.normal(0.0, 0.03, size=NUM_GLOBAL_STYLE).astype(np.float32), 0.0, 1.0)

    context_ids = np.array([occ_i, fmt_i, mood_i, script_i, subj_i, dens_i, harm_i, var_i], dtype=np.int64)
    return {
        "subject_rgba": subject_rgba,
        "context_ids": context_ids,
        "text_stats": text_stats,
        "boxes": boxes,
        "presence": presence,
        "layer_props": props,
        "palette": palette,
        "global_style": global_style,
    }


def generate_dataset_npz(out_path: str, n_samples: int, seed: int = 42, img_size: int = 128) -> str:
    """Generate a compact .npz shard of synthetic NepCanvas training examples."""
    rng = np.random.default_rng(seed)
    subject_rgba = np.empty((n_samples, 4, img_size, img_size), dtype=np.uint8)
    context_ids = np.empty((n_samples, 8), dtype=np.int16)
    text_stats = np.empty((n_samples, NUM_TEXT_STATS), dtype=np.float32)
    boxes = np.empty((n_samples, NUM_SLOTS, 4), dtype=np.float32)
    presence = np.empty((n_samples, NUM_SLOTS), dtype=np.float32)
    layer_props = np.empty((n_samples, NUM_SLOTS, NUM_LAYER_PROPS), dtype=np.float32)
    palette = np.empty((n_samples, NUM_PALETTE_COLORS, 3), dtype=np.float32)
    global_style = np.empty((n_samples, NUM_GLOBAL_STYLE), dtype=np.float32)

    for i in range(n_samples):
        s = synthesize_sample(rng, img_size=img_size)
        subject_rgba[i] = np.clip(s["subject_rgba"] * 255.0 + 0.5, 0, 255).astype(np.uint8)
        context_ids[i] = s["context_ids"].astype(np.int16)
        text_stats[i] = s["text_stats"]
        boxes[i] = s["boxes"]
        presence[i] = s["presence"]
        layer_props[i] = s["layer_props"]
        palette[i] = s["palette"]
        global_style[i] = s["global_style"]

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    np.savez_compressed(
        out_path,
        subject_rgba=subject_rgba,
        context_ids=context_ids,
        text_stats=text_stats,
        boxes=boxes,
        presence=presence,
        layer_props=layer_props,
        palette=palette,
        global_style=global_style,
    )
    return out_path


class NepCanvasDataset(Dataset):
    """Loads pre-generated .npz shards or synthesizes samples on the fly."""

    def __init__(self, npz_paths: List[str] | None = None, online_len: int = 0, seed: int = 42, img_size: int = 128):
        self.online_len = online_len
        self.seed = seed
        self.img_size = img_size
        self.data = None
        if npz_paths:
            arrays = [np.load(p) for p in npz_paths]
            self.data = {
                k: np.concatenate([a[k] for a in arrays], axis=0)
                for k in ("subject_rgba", "context_ids", "text_stats", "boxes", "presence", "layer_props", "palette", "global_style")
            }

    def __len__(self) -> int:
        if self.data is not None:
            return int(self.data["boxes"].shape[0])
        return self.online_len

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        if self.data is not None:
            return {
                "subject_rgba": torch.from_numpy(self.data["subject_rgba"][idx].astype(np.float32) / 255.0),
                "context_ids": torch.from_numpy(self.data["context_ids"][idx].astype(np.int64)),
                "text_stats": torch.from_numpy(self.data["text_stats"][idx]),
                "boxes": torch.from_numpy(self.data["boxes"][idx]),
                "presence": torch.from_numpy(self.data["presence"][idx]),
                "layer_props": torch.from_numpy(self.data["layer_props"][idx]),
                "palette": torch.from_numpy(self.data["palette"][idx]),
                "global_style": torch.from_numpy(self.data["global_style"][idx]),
            }
        rng = np.random.default_rng(self.seed + idx * 10007)
        s = synthesize_sample(rng, img_size=self.img_size)
        return {k: torch.from_numpy(v) for k, v in s.items()}
