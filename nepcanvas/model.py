"""NepCanvas neural architecture: coupled visual-subject + layout + palette + typography transformer.

Designed for static, browser-clean ONNX export (WebGPU + WASM) under 50 MB:
- nepcanvas_s1: ~6.8M params (~13.5 MB FP16, ~7 MB INT8) — instant browser & mobile engine
- nepcanvas_l1: ~19M params  (~38 MB FP16, ~19 MB INT8)  — flagship high-capacity design engine
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .schema import (
    CONTEXT_VOCAB_SIZES,
    NUM_GLOBAL_STYLE,
    NUM_LAYER_PROPS,
    NUM_PALETTE_COLORS,
    NUM_SLOTS,
    NUM_TEXT_STATS,
)


@dataclass(frozen=True)
class NepCanvasConfig:
    name: str
    d_model: int
    n_heads: int
    n_layers: int
    ff_mult: int = 4
    vis_channels: Tuple[int, int, int, int] = (32, 64, 128, 256)
    dropout: float = 0.08
    img_size: int = 128


PRESETS: Dict[str, NepCanvasConfig] = {
    "nepcanvas_s1": NepCanvasConfig(
        name="nepcanvas_s1",
        d_model=256,
        n_heads=8,
        n_layers=6,
        ff_mult=4,
        vis_channels=(32, 64, 128, 256),
        dropout=0.06,
    ),
    "nepcanvas_l1": NepCanvasConfig(
        name="nepcanvas_l1",
        d_model=384,
        n_heads=8,
        n_layers=8,
        ff_mult=4,
        vis_channels=(48, 96, 192, 384),
        dropout=0.08,
    ),
    "nepcanvas_teacher": NepCanvasConfig(
        name="nepcanvas_teacher",
        d_model=768,
        n_heads=12,
        n_layers=12,
        ff_mult=4,
        vis_channels=(64, 128, 256, 512),
        dropout=0.10,
    ),
}


class DSConvBlock(nn.Module):
    """Depthwise-separable residual block (ONNX/WebGPU friendly, no exotic ops)."""

    def __init__(self, c_in: int, c_out: int, stride: int = 1):
        super().__init__()
        self.proj = (
            nn.Sequential(
                nn.Conv2d(c_in, c_out, 1, stride=stride, bias=False),
                nn.BatchNorm2d(c_out),
            )
            if (c_in != c_out or stride != 1)
            else nn.Identity()
        )
        self.net = nn.Sequential(
            nn.Conv2d(c_in, c_in, 3, stride=stride, padding=1, groups=c_in, bias=False),
            nn.BatchNorm2d(c_in),
            nn.SiLU(inplace=True),
            nn.Conv2d(c_in, c_out, 1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.SiLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, stride=1, padding=1, groups=c_out, bias=False),
            nn.BatchNorm2d(c_out),
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.net(x) + self.proj(x))


class SubjectVisionEncoder(nn.Module):
    """Encodes [B, 4, 128, 128] (RGB + Alpha subject cutout) into 64 spatial tokens [B, 64, D]."""

    def __init__(self, channels: Tuple[int, int, int, int], d_model: int):
        super().__init__()
        c1, c2, c3, c4 = channels
        self.stem = nn.Sequential(
            nn.Conv2d(4, c1, 3, stride=2, padding=1, bias=False),  # 64x64
            nn.BatchNorm2d(c1),
            nn.SiLU(inplace=True),
        )
        self.stage1 = nn.Sequential(DSConvBlock(c1, c2, stride=2), DSConvBlock(c2, c2))  # 32x32
        self.stage2 = nn.Sequential(DSConvBlock(c2, c3, stride=2), DSConvBlock(c3, c3))  # 16x16
        self.stage3 = nn.Sequential(DSConvBlock(c3, c4, stride=2), DSConvBlock(c4, c4))  # 8x8 -> 64 tokens
        self.proj = nn.Linear(c4, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, 64, d_model) * 0.02)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = self.stage1(h)
        h = self.stage2(h)
        h = self.stage3(h)  # [B, c4, 8, 8]
        b, c, hh, ww = h.shape
        tokens = h.reshape(b, c, hh * ww).transpose(1, 2)  # [B, 64, c4]
        return self.norm(self.proj(tokens) + self.pos_embed)


class ExplicitMHA(nn.Module):
    """Explicit multi-head attention using basic matmul + softmax for 100% ONNX opset-17 portability."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.d_head)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.o_proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, q: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        b, lq, _ = q.shape
        lk = kv.shape[1]
        qh = self.q_proj(q).reshape(b, lq, self.n_heads, self.d_head).transpose(1, 2)
        kh = self.k_proj(kv).reshape(b, lk, self.n_heads, self.d_head).transpose(1, 2)
        vh = self.v_proj(kv).reshape(b, lk, self.n_heads, self.d_head).transpose(1, 2)
        attn = torch.matmul(qh, kh.transpose(-2, -1)) * self.scale
        attn = torch.softmax(attn, dim=-1)
        attn = self.drop(attn)
        out = torch.matmul(attn, vh).transpose(1, 2).reshape(b, lq, self.d_model)
        return self.o_proj(out)


class DesignDecoderBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ff_mult: int = 4, dropout: float = 0.08):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = ExplicitMHA(d_model, n_heads, dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.cross_attn = ExplicitMHA(d_model, n_heads, dropout)
        self.norm3 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * ff_mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * ff_mult, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.norm1(x), self.norm1(x))
        x = x + self.cross_attn(self.norm2(x), memory)
        x = x + self.ffn(self.norm3(x))
        return x


class NepCanvasNet(nn.Module):
    """Coupled Nepali poster/thumbnail design generator.

    Inputs:
        subject_rgba: float32 [B, 4, 128, 128] in [0, 1] (RGB + Alpha; zeros if no subject)
        context_ids:  int64   [B, 8] (occasion, fmt, mood, script, subject_mode, density, harmony, variation)
        text_stats:   float32 [B, 12] in [0, 1]

    Outputs (tuple of 5 tensors):
        boxes:        float32 [B, 12, 4]  in [0, 1] (cx, cy, w, h)
        presence:     float32 [B, 12]     in [0, 1]
        layer_props:  float32 [B, 12, 8]  in [0, 1]
        palette:      float32 [B, 6, 3]   in [0, 1] (RGB)
        global_style: float32 [B, 16]     in [0, 1]
    """

    def __init__(self, cfg: NepCanvasConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model

        self.vision = SubjectVisionEncoder(cfg.vis_channels, d)
        self.ctx_embeds = nn.ModuleList([nn.Embedding(v, d) for v in CONTEXT_VOCAB_SIZES])
        self.ctx_pos = nn.Parameter(torch.randn(1, len(CONTEXT_VOCAB_SIZES), d) * 0.02)

        self.text_proj = nn.Sequential(
            nn.Linear(NUM_TEXT_STATS, d),
            nn.GELU(),
            nn.Linear(d, d),
            nn.LayerNorm(d),
        )

        # Learnable queries: 12 layout slots + 6 palette colors + 1 global style = 19 queries
        self.num_queries = NUM_SLOTS + NUM_PALETTE_COLORS + 1
        self.queries = nn.Parameter(torch.randn(1, self.num_queries, d) * 0.02)
        self.cond_to_query = nn.Sequential(
            nn.Linear(d, d),
            nn.GELU(),
            nn.Linear(d, d),
        )

        self.blocks = nn.ModuleList(
            [DesignDecoderBlock(d, cfg.n_heads, cfg.ff_mult, cfg.dropout) for _ in range(cfg.n_layers)]
        )
        self.out_norm = nn.LayerNorm(d)

        self.box_head = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 4))
        self.pres_head = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 1))
        self.prop_head = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, NUM_LAYER_PROPS))
        self.pal_head = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 3))
        self.style_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, NUM_GLOBAL_STYLE))

    def forward(
        self,
        subject_rgba: torch.Tensor,
        context_ids: torch.Tensor,
        text_stats: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b = subject_rgba.shape[0]
        vis_toks = self.vision(subject_rgba)  # [B, 64, D]

        ctx_list = [emb(context_ids[:, i]) for i, emb in enumerate(self.ctx_embeds)]
        ctx_toks = torch.stack(ctx_list, dim=1) + self.ctx_pos  # [B, 8, D]
        txt_tok = self.text_proj(text_stats).unsqueeze(1)  # [B, 1, D]

        memory = torch.cat([vis_toks, ctx_toks, txt_tok], dim=1)  # [B, 73, D]
        cond_pool = self.cond_to_query(ctx_toks.mean(dim=1) + txt_tok.squeeze(1)).unsqueeze(1)
        q = self.queries.expand(b, -1, -1) + cond_pool

        for blk in self.blocks:
            q = blk(q, memory)
        q = self.out_norm(q)

        slot_q = q[:, :NUM_SLOTS, :]
        pal_q = q[:, NUM_SLOTS : NUM_SLOTS + NUM_PALETTE_COLORS, :]
        style_q = q[:, -1, :]

        boxes = torch.sigmoid(self.box_head(slot_q))
        presence = torch.sigmoid(self.pres_head(slot_q).squeeze(-1))
        layer_props = torch.sigmoid(self.prop_head(slot_q))
        palette = torch.sigmoid(self.pal_head(pal_q))
        global_style = torch.sigmoid(self.style_head(style_q))
        return boxes, presence, layer_props, palette, global_style


def build_model(preset: str = "nepcanvas_s1") -> NepCanvasNet:
    if preset not in PRESETS:
        raise ValueError(f"Unknown preset {preset!r}; choose from {list(PRESETS)}")
    return NepCanvasNet(PRESETS[preset])


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
