"""NepMatte: tiny trimap-free portrait matting network for ID-card photos.

Design goals (see docs/DESIGN.md):
  * export-friendly: only Conv/BN/ReLU/Resize/Mul/Sigmoid/GlobalAvgPool; no dynamic shapes, no grid_sample,
    no attention -> runs on ONNX Runtime (XNNPACK / NNAPI / WASM / WebGPU), LiteRT, CoreML, OpenVINO.
  * accurate edges: progressive refinement 1/8 -> 1/4 -> 1/2 -> 1/1 with logit residuals, fed by a cheap
    full-resolution detail path (hair strands, ears, collars) - the part ID cards care about.
  * trimap-free: a context block (global gate + large-kernel depthwise conv) supplies the "who is the
    subject" semantics that matting nets usually get from a trimap.
  * one code path for both families: `NepMatte-S*` (phones) and `NepMatte-L*` (desktop/web CPU) differ only
    in config (encoder, widths, depth of fuse blocks, detail width).
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class NepMatteConfig:
    name: str = "nepmatte_s1"
    encoder: str = "mobilenetv4_conv_small.e2400_r224_in1k"
    pretrained: bool = True
    dec_ch: Tuple[int, int, int, int] = (96, 64, 48, 32)  # widths at strides 32,16,8,4
    fuse_depth: int = 1  # DSConv blocks per fuse stage
    detail_ch: int = 16  # width of the stride-2 detail path
    full_ch: int = 8  # width of the full-resolution head
    full_dense: bool = False  # L models: dense 3x3 at full-res instead of depthwise
    ctx_kernel: int = 7
    drop_path: float = 0.0
    infer_hw: Tuple[int, int] = (512, 384)  # (H, W) default deployment resolution

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "NepMatteConfig":
        d = dict(d)
        for k in ("dec_ch", "infer_hw"):
            if k in d:
                d[k] = tuple(d[k])
        return NepMatteConfig(**d)


def cbr(i: int, o: int, k: int = 3, s: int = 1) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(i, o, k, s, k // 2, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class DSConv(nn.Module):
    """Depthwise 3x3 + pointwise 1x1 (BN+ReLU after each)."""

    def __init__(self, i: int, o: int):
        super().__init__()
        self.dw = nn.Sequential(nn.Conv2d(i, i, 3, 1, 1, groups=i, bias=False), nn.BatchNorm2d(i), nn.ReLU(inplace=True))
        self.pw = nn.Sequential(nn.Conv2d(i, o, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pw(self.dw(x))


class Context(nn.Module):
    """Global-gate + large-kernel depthwise context (attention-free)."""

    def __init__(self, c: int, k: int = 7):
        super().__init__()
        self.dw = nn.Sequential(nn.Conv2d(c, c, k, 1, k // 2, groups=c, bias=False), nn.BatchNorm2d(c))
        self.dw2 = nn.Sequential(nn.Conv2d(c, c, 3, 1, 3, dilation=3, groups=c, bias=False), nn.BatchNorm2d(c))
        self.pw = nn.Sequential(nn.Conv2d(c, c, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True))
        self.gate = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(c, c, 1), nn.Sigmoid())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.pw(self.dw2(self.dw(x)))
        return x + y * self.gate(x)


class Fuse(nn.Module):
    """upsample(low) ++ skip -> DSConv x depth."""

    def __init__(self, c_low: int, c_skip: int, c_out: int, depth: int = 1):
        super().__init__()
        self.skip = cbr(c_skip, c_out, 1) if c_skip != c_out else nn.Identity()
        layers: List[nn.Module] = [DSConv(c_low + c_out, c_out)]
        for _ in range(depth - 1):
            layers.append(DSConv(c_out, c_out))
        self.body = nn.Sequential(*layers)

    def forward(self, low: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        low = F.interpolate(low, scale_factor=2.0, mode="bilinear", align_corners=False)
        return self.body(torch.cat([low, self.skip(skip)], 1))


class NepMatte(nn.Module):
    def __init__(self, cfg: NepMatteConfig):
        super().__init__()
        import timm

        self.cfg = cfg
        enc = timm.create_model(cfg.encoder, pretrained=cfg.pretrained, features_only=True, drop_path_rate=cfg.drop_path)
        reds = list(enc.feature_info.reduction())
        chs = list(enc.feature_info.channels())
        self._sel = [reds.index(r) for r in (4, 8, 16, 32)]
        e1, e2, e3, e4 = [chs[i] for i in self._sel]
        self.encoder = enc
        d4, d3, d2, d1 = cfg.dec_ch  # strides 32, 16, 8, 4

        self.proj4 = cbr(e4, d4, 1)
        self.ctx = Context(d4, cfg.ctx_kernel)
        self.f3 = Fuse(d4, e3, d3, cfg.fuse_depth)
        self.f2 = Fuse(d3, e2, d2, cfg.fuse_depth)
        self.f1 = Fuse(d2, e1, d1, cfg.fuse_depth)

        dc = cfg.detail_ch
        self.stem = nn.Sequential(cbr(3, dc, 3, 2), DSConv(dc, dc))
        self.f0 = Fuse(d1, dc, dc, 1)

        # prediction heads (logits)
        self.head8 = nn.Conv2d(d2, 4, 1)  # 1 alpha logit + 3 trimap logits (aux supervision)
        self.head4 = nn.Sequential(DSConv(d1, d1), nn.Conv2d(d1, 1, 1))
        self.head2 = nn.Sequential(DSConv(dc, dc), nn.Conv2d(dc, 1, 1))

        fc = cfg.full_ch
        if cfg.full_dense:
            self.full = nn.Sequential(cbr(3 + dc, fc * 2, 3), cbr(fc * 2, fc, 3), nn.Conv2d(fc, 1, 3, 1, 1))
        else:
            self.full = nn.Sequential(
                cbr(3 + dc, fc, 1),
                nn.Conv2d(fc, fc, 3, 1, 1, groups=fc, bias=False),
                nn.BatchNorm2d(fc),
                nn.ReLU(inplace=True),
                nn.Conv2d(fc, 1, 1),
            )
        # start residual heads near zero so refinement stages begin as identity on the coarse logit
        for m in (self.head4[-1], self.head2[-1], self.full[-1]):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1) * 255.0, persistent=False)
        self.register_buffer("inv_std", 1.0 / (torch.tensor(IMAGENET_STD).view(1, 3, 1, 1) * 255.0), persistent=False)

    # --- helpers -------------------------------------------------------------------------------------
    def normalize(self, x255: torch.Tensor) -> torch.Tensor:
        return (x255 - self.mean) * self.inv_std

    def _logits(self, x255: torch.Tensor) -> Dict[str, torch.Tensor]:
        x = self.normalize(x255)
        feats = self.encoder(x)
        e1, e2, e3, e4 = [feats[i] for i in self._sel]
        p4 = self.ctx(self.proj4(e4))
        p3 = self.f3(p4, e3)
        p2 = self.f2(p3, e2)
        h8 = self.head8(p2)
        l8 = h8[:, :1]
        p1 = self.f1(p2, e1)
        l4 = F.interpolate(l8, scale_factor=2.0, mode="bilinear", align_corners=False) + self.head4(p1)
        s = self.stem(x)
        p0 = self.f0(p1, s)
        l2 = F.interpolate(l4, scale_factor=2.0, mode="bilinear", align_corners=False) + self.head2(p0)
        up0 = F.interpolate(p0, scale_factor=2.0, mode="bilinear", align_corners=False)
        l1 = F.interpolate(l2, scale_factor=2.0, mode="bilinear", align_corners=False) + self.full(torch.cat([x, up0], 1))
        return {"l8": l8, "tri8": h8[:, 1:], "l4": l4, "l2": l2, "l1": l1}

    def forward(self, x255: torch.Tensor, aux: bool = False):
        """x255: float tensor [B,3,H,W] with RGB values in 0..255 (normalisation is inside the graph).
        H and W must be multiples of 32. Returns alpha [B,1,H,W] in 0..1 (or a dict of logits if aux)."""
        out = self._logits(x255)
        if aux:
            return out
        return torch.sigmoid(out["l1"])


# ---- presets -----------------------------------------------------------------------------------------
PRESETS: Dict[str, NepMatteConfig] = {
    # phones: S0 = ultra-low-end (<2 GB RAM, old SoCs); S1 = default; S2 = high-end phones / tablets
    "nepmatte_s0": NepMatteConfig(
        name="nepmatte_s0", encoder="mobilenetv3_small_100.lamb_in1k", dec_ch=(64, 48, 32, 24), detail_ch=12, full_ch=6,
        infer_hw=(416, 320),
    ),
    "nepmatte_s1": NepMatteConfig(
        name="nepmatte_s1", encoder="mobilenetv4_conv_small.e2400_r224_in1k", dec_ch=(96, 64, 48, 32), detail_ch=16,
        full_ch=8, infer_hw=(512, 384),
    ),
    "nepmatte_s2": NepMatteConfig(
        name="nepmatte_s2", encoder="mobilenetv4_conv_medium.e500_r256_in1k", dec_ch=(128, 80, 56, 40), fuse_depth=1,
        detail_ch=16, full_ch=8, infer_hw=(512, 384),
    ),
    # desktop / laptop / web (CPU-only mid-range PCs): bigger encoder, deeper fuse, dense full-res head
    "nepmatte_l1": NepMatteConfig(
        name="nepmatte_l1", encoder="mobilenetv4_conv_large.e600_r384_in1k", dec_ch=(192, 128, 96, 64), fuse_depth=2,
        detail_ch=24, full_ch=12, full_dense=True, infer_hw=(768, 576),
    ),
    "nepmatte_l0": NepMatteConfig(
        name="nepmatte_l0", encoder="mobilenetv4_conv_medium.e500_r256_in1k", dec_ch=(160, 112, 80, 56), fuse_depth=2,
        detail_ch=24, full_ch=12, full_dense=True, infer_hw=(640, 480),
    ),
}


def build(name_or_cfg, pretrained: Optional[bool] = None) -> NepMatte:
    cfg = PRESETS[name_or_cfg] if isinstance(name_or_cfg, str) else name_or_cfg
    if pretrained is not None:
        cfg = NepMatteConfig.from_dict({**cfg.to_dict(), "pretrained": pretrained})
    return NepMatte(cfg)


def count_params(m: nn.Module) -> float:
    return sum(p.numel() for p in m.parameters()) / 1e6
