"""Shared schema, vocabularies, Nepali copy banks, and structured scene representation (v2)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, List, Tuple

OCCASIONS: Tuple[str, ...] = (
    "dashain",
    "tihar",
    "holi",
    "teej",
    "new_year",
    "lhosar",
    "buddha_jayanti",
    "sale_offer",
    "event_concert",
    "youtube_thumb",
    "school_notice",
    "editorial_quote",
)

FORMATS: Tuple[str, ...] = (
    "ig_post_4x5",      # 1080 x 1350
    "ig_square_1x1",    # 1080 x 1080
    "story_9x16",       # 1080 x 1920
    "yt_thumb_16x9",    # 1280 x 720
    "fb_banner_16x9",   # 1600 x 900
)

FORMAT_SIZES: Dict[str, Tuple[int, int]] = {
    "ig_post_4x5": (1080, 1350),
    "ig_square_1x1": (1080, 1080),
    "story_9x16": (1080, 1920),
    "yt_thumb_16x9": (1280, 720),
    "fb_banner_16x9": (1600, 900),
}

STYLE_MOODS: Tuple[str, ...] = (
    "m3_expressive",        # Google Material 3 Expressive: tonal layering, organic shapes, bold type
    "anthropic_editorial",  # Anthropic editorial warmth: parchment/terracotta/charcoal, airy serif+sans
    "festive_luxury",
    "modern_minimal",
    "editorial_bold",
    "warm_heritage",
    "dark_neon",
    "kinetic_pop",
    "clean_glass",
    "brutalist_zine",
)

SCRIPT_MODES: Tuple[str, ...] = (
    "devanagari",
    "bilingual",
    "latin",
)

SUBJECT_MODES: Tuple[str, ...] = (
    "none",
    "portrait_cutout",
    "full_bleed_photo",
)

TEXT_DENSITIES: Tuple[str, ...] = (
    "punchy_short",
    "balanced",
    "info_rich",
)

PALETTE_HARMONIES: Tuple[str, ...] = (
    "auto_harmonize",
    "m3_tonal_expressive",
    "warm_editorial",
    "vibrant_festive",
    "dark_luxury",
    "light_airy",
)

NUM_VARIATIONS = 16

SLOTS: Tuple[str, ...] = (
    "subject",          # 0
    "kicker_badge",     # 1
    "headline",         # 2
    "subheadline",      # 3
    "cta_footer",       # 4
    "scrim_surface",    # 5
    "accent_shape_1",   # 6
    "accent_shape_2",   # 7
    "accent_shape_3",   # 8
    "logo_mark",        # 9
    "date_meta",        # 10
    "frame_ornament",   # 11
)

TEXT_SLOT_INDICES: Tuple[int, ...] = (1, 2, 3, 4, 10)
NUM_SLOTS = len(SLOTS)
NUM_LAYER_PROPS = 8
NUM_PALETTE_COLORS = 6
NUM_GLOBAL_STYLE = 16
NUM_TEXT_STATS = 12
CONTEXT_VOCAB_SIZES: Tuple[int, ...] = (
    len(OCCASIONS),
    len(FORMATS),
    len(STYLE_MOODS),
    len(SCRIPT_MODES),
    len(SUBJECT_MODES),
    len(TEXT_DENSITIES),
    len(PALETTE_HARMONIES),
    NUM_VARIATIONS,
)

PALETTE_ROLES: Tuple[str, ...] = (
    "bg_primary",
    "bg_secondary",
    "surface",
    "ink_primary",
    "ink_secondary",
    "accent",
)


@dataclass
class LayerBox:
    slot: str
    active: bool
    cx: float
    cy: float
    w: float
    h: float
    align: float = 0.0
    z_order: float = 0.5
    font_scale: float = 0.5
    font_weight: float = 0.6
    opacity: float = 1.0
    corner_radius: float = 0.1
    rotation: float = 0.0
    color_role: float = 0.5


@dataclass
class DesignScene:
    occasion: str
    fmt: str
    style_mood: str
    script_mode: str
    subject_mode: str
    palette: Dict[str, str]
    layers: List[LayerBox] = field(default_factory=list)
    global_style: Dict[str, float] = field(default_factory=dict)
    texts: Dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return asdict(self)


def devanagari_ratio(text: str) -> float:
    if not text:
        return 0.0
    non_space = [ch for ch in text if not ch.isspace()]
    if not non_space:
        return 0.0
    deva = sum(1 for ch in non_space if 0x0900 <= ord(ch) <= 0x097F)
    return deva / len(non_space)


def encode_text_stats(
    headline: str = "",
    subheadline: str = "",
    kicker: str = "",
    cta: str = "",
    subject_bbox: Tuple[float, float, float, float] = (0.5, 0.5, 0.0, 0.0),
) -> List[float]:
    return [
        min(1.0, len(headline) / 60.0),
        min(1.0, len(headline.split()) / 12.0),
        devanagari_ratio(headline),
        min(1.0, len(subheadline) / 100.0),
        min(1.0, len(subheadline.split()) / 20.0),
        devanagari_ratio(subheadline),
        min(1.0, len(kicker) / 30.0),
        min(1.0, len(cta) / 50.0),
        float(subject_bbox[0]),
        float(subject_bbox[1]),
        float(subject_bbox[2]),
        float(subject_bbox[3]),
    ]


def rgb01_to_hex(rgb: Tuple[float, float, float]) -> str:
    r = max(0, min(255, int(round(rgb[0] * 255.0))))
    g = max(0, min(255, int(round(rgb[1] * 255.0))))
    b = max(0, min(255, int(round(rgb[2] * 255.0))))
    return f"#{r:02x}{g:02x}{b:02x}"


def hex_to_rgb01(h: str) -> Tuple[float, float, float]:
    h = h.lstrip("#")
    return (int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0)
