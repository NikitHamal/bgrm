"""NepMatte: tiny trimap-free portrait matting network for ID-card photos.

Design goals (see docs/DESIGN.md):
  * export-friendly: only Conv/BN/ReLU/Resize/Mul/Sigmoid/GlobalAvgPool; no dynamic shapes, no grid_sample,
    no attention -> runs on ONNX Runtime (XNNPACK / NNAPI / WASM / WebGPU), LiteRT, CoreML, OpenVINO.
  * accurate edges: progressive refinement 1/8 -> 1/4 -> 1/2 -> 1/1 with logit residuals, fed by a cheap
    full-resolution detail path (hair strands, ears, collars) - the part ID cards care about.
  * trimap-free: a context block (v1: global gate + large-kernel DW; v2: multi-scale ASPP + global pool +
    channel gate) supplies the "who is the subject" semantics that matting nets usually get from a trimap.
  * v2 breakthrough: boundary-aware full-res head receives coarse alpha + boundary uncertainty 4*p*(1-p)
    alongside RGB and detail features, targeting hair strands, glasses, and hard low-contrast edges.
  * one code path for all families: `NepMatte-S*` (phones), `NepMatte-L*` (desktop/web), `NepMatte-Pro`
    (flagship accuracy king & distillation teacher).
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple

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
    full_dense: bool = False  # L/Pro models: dense 3x3 at full-res instead of depthwise
    ctx_kernel: int = 7
    drop_path: float = 0.0
    infer_hw: Tuple[int, int] = (512, 384)  # (H, W) default deployment resolution
    version: int = 1  # 1 = original v1 (backward compat); 2 = PyramidContext + boundary-aware full head

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "NepMatteConfig":
        d = dict(d)
        for k in ("dec_ch", "infer_hw"):
            if k in d:
                d[k] = tuple(d[k])
        return NepMatteConfig(**d)


def cbr(i: int, o: int, k: int = 3, s: int = 1, d: int = 1) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(i, o, k, s, (k // 2) * d, dilation=d, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class DSConv(nn.Module):
    """Depthwise 3x3 + pointwise 1x1 (BN+ReLU after each)."""

    def __init__(self, i: int, o: int):
        super().__init__()
        self.dw = nn.Sequential(nn.Conv2d(i, i, 3, 1, 1, groups=i, bias=False), nn.BatchNorm2d(i), nn.ReLU(inplace=True))
        self.pw = nn.Sequential(nn.Conv2d(i, o, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pw(self.dw(x))


class Context(nn.Module):
    """v1: Global-gate + large-kernel depthwise context (attention-free)."""

    def __init__(self, c: int, k: int = 7):
        super().__init__()
        self.dw = nn.Sequential(nn.Conv2d(c, c, k, 1, k // 2, groups=c, bias=False), nn.BatchNorm2d(c))
        self.dw2 = nn.Sequential(nn.Conv2d(c, c, 3, 1, 3, dilation=3, groups=c, bias=False), nn.BatchNorm2d(c))
        self.pw = nn.Sequential(nn.Conv2d(c, c, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True))
        self.gate = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(c, c, 1), nn.Sigmoid())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.pw(self.dw2(self.dw(x)))
        return x + y * self.gate(x)


class PyramidContext(nn.Module):
    """v2: Multi-scale ASPP + large-kernel DW + global pooling context (100% static-shape ONNX-clean).

    Gives every 1/32 feature token full-silhouette context across 4 receptive-field scales so dark-on-dark,
    edge-cropped, and distractor-person scenes never lose global subject coherence.
    """

    def __init__(self, c: int, k: int = 7):
        super().__init__()
        mid = max(32, c // 2)
        self.b0 = cbr(c, mid, 1)
        self.b1 = nn.Sequential(
            nn.Conv2d(c, c, k, 1, k // 2, groups=c, bias=False),
            nn.BatchNorm2d(c),
            nn.ReLU(inplace=True),
            cbr(c, mid, 1),
        )
        self.b2 = nn.Sequential(
            nn.Conv2d(c, c, 3, 1, 2, dilation=2, groups=c, bias=False),
            nn.BatchNorm2d(c),
            nn.ReLU(inplace=True),
            cbr(c, mid, 1),
        )
        self.b3 = nn.Sequential(
            nn.Conv2d(c, c, 3, 1, 4, dilation=4, groups=c, bias=False),
            nn.BatchNorm2d(c),
            nn.ReLU(inplace=True),
            cbr(c, mid, 1),
        )
        self.gp = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(c, mid, 1, bias=False), nn.ReLU(inplace=True))
        self.fuse = cbr(mid * 5, c, 1)
        self.gate = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(c, c, 1), nn.Sigmoid())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gp = self.gp(x).expand(-1, -1, x.shape[2], x.shape[3])
        y = self.fuse(torch.cat([self.b0(x), self.b1(x), self.b2(x), self.b3(x), gp], 1))
        return x + y * self.gate(y)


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




class DINOv2DualEncoder(nn.Module):
    """v4 Breakthrough Dual-Stream Encoder:
    - Semantic Stream: DINOv2 ViT-B/14 or ViT-S/14 (with 4 registers, 142M-image self-supervised)
      at static (518, 392) -> 37x28 dense patch tokens -> 4 multi-scale taps [2, 5, 8, 11].
    - Detail Stream: Lightweight MobileNetV4 CNN on full-resolution input (768x576) -> strides 4,8,16,32.
    Fuses global lighting-invariant DINOv2 semantics with razor-sharp local hair/edge detail at all 4 scales.
    100% static-shape ONNX exportable.
    """

    def __init__(
        self,
        dino_name: str,
        cnn_name: str,
        pretrained: bool = True,
        drop_path: float = 0.1,
        dino_hw: Tuple[int, int] = (518, 392),
    ):
        super().__init__()
        import timm

        self.dino_hw = dino_hw
        self.vit = timm.create_model(
            dino_name, pretrained=pretrained, dynamic_img_size=True, drop_path_rate=drop_path
        )
        n_blk = len(self.vit.blocks)
        self.taps = [n_blk // 4 - 1, n_blk // 2 - 1, (3 * n_blk) // 4 - 1, n_blk - 1]
        v_dim = self.vit.embed_dim

        self.cnn = timm.create_model(
            cnn_name, pretrained=pretrained, features_only=True, drop_path_rate=drop_path * 0.5
        )
        reds = list(self.cnn.feature_info.reduction())
        chs = list(self.cnn.feature_info.channels())
        self._cnn_sel = [reds.index(r) for r in (4, 8, 16, 32)]
        c1, c2, c3, c4 = [chs[i] for i in self._cnn_sel]

        # Project DINOv2 taps & fuse with CNN detail stream at strides 4, 8, 16, 32
        p_dims = (min(128, v_dim // 3), min(192, v_dim // 2), min(256, v_dim // 2), min(384, v_dim))
        self.v_proj = nn.ModuleList([cbr(v_dim, pd, 1) for pd in p_dims])
        self.out_chs = (c1 + p_dims[0], c2 + p_dims[1], c3 + p_dims[2], c4 + p_dims[3])
        self.fuse = nn.ModuleList([cbr(oc, oc, 1) for oc in self.out_chs])

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        c_feats = self.cnn(x)
        cs = [c_feats[i] for i in self._cnn_sel]
        xv = F.interpolate(x, size=self.dino_hw, mode="bilinear", align_corners=False)
        vs = self.vit.forward_intermediates(
            xv, indices=self.taps, return_prefix_tokens=False, output_fmt="NCHW", intermediates_only=True
        )
        out: List[torch.Tensor] = []
        for ci, vi, vp, fu in zip(cs, vs, self.v_proj, self.fuse):
            v_up = F.interpolate(vp(vi), size=ci.shape[-2:], mode="bilinear", align_corners=False)
            out.append(fu(torch.cat([ci, v_up], 1)))
        return out


class NepMatte(nn.Module):
    def __init__(self, cfg: NepMatteConfig):
        super().__init__()
        import timm

        self.cfg = cfg
        if cfg.encoder.startswith("dinov2_dual:"):
            _, dino_name, cnn_name = cfg.encoder.split(":", 2)
            enc = DINOv2DualEncoder(dino_name, cnn_name, pretrained=cfg.pretrained, drop_path=cfg.drop_path)
            self._sel = [0, 1, 2, 3]
            e1, e2, e3, e4 = enc.out_chs
            self.encoder = enc
        else:
            enc = timm.create_model(cfg.encoder, pretrained=cfg.pretrained, features_only=True, drop_path_rate=cfg.drop_path)
            reds = list(enc.feature_info.reduction())
            chs = list(enc.feature_info.channels())
            self._sel = [reds.index(r) for r in (4, 8, 16, 32)]
            e1, e2, e3, e4 = [chs[i] for i in self._sel]
            self.encoder = enc
        d4, d3, d2, d1 = cfg.dec_ch  # strides 32, 16, 8, 4

        self.proj4 = cbr(e4, d4, 1)
        self.ctx = PyramidContext(d4, cfg.ctx_kernel) if cfg.version >= 2 else Context(d4, cfg.ctx_kernel)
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
        full_in = (3 + dc + 2) if cfg.version >= 2 else (3 + dc)
        if cfg.full_dense:
            self.full = nn.Sequential(cbr(full_in, fc * 2, 3), cbr(fc * 2, fc, 3), nn.Conv2d(fc, 1, 3, 1, 1))
        else:
            self.full = nn.Sequential(
                cbr(full_in, fc, 1),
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
        up_l2 = F.interpolate(l2, scale_factor=2.0, mode="bilinear", align_corners=False)
        if self.cfg.version >= 2:
            p2_up = torch.sigmoid(up_l2)
            unc = 4.0 * p2_up * (1.0 - p2_up)  # peaks at 1.0 along hair/collar boundaries, 0 in interiors
            l1 = up_l2 + self.full(torch.cat([x, up0, p2_up, unc], 1))
        else:
            l1 = up_l2 + self.full(torch.cat([x, up0], 1))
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
    # --- v1 presets (preserved verbatim for checkpoint compatibility) ---
    "nepmatte_s0": NepMatteConfig(
        name="nepmatte_s0", encoder="mobilenetv3_small_100.lamb_in1k", dec_ch=(64, 48, 32, 24), detail_ch=12, full_ch=6,
        infer_hw=(416, 320), version=1,
    ),
    "nepmatte_s1": NepMatteConfig(
        name="nepmatte_s1", encoder="mobilenetv4_conv_small.e2400_r224_in1k", dec_ch=(96, 64, 48, 32), detail_ch=16,
        full_ch=8, infer_hw=(512, 384), version=1,
    ),
    "nepmatte_s2": NepMatteConfig(
        name="nepmatte_s2", encoder="mobilenetv4_conv_medium.e500_r256_in1k", dec_ch=(128, 80, 56, 40), fuse_depth=1,
        detail_ch=16, full_ch=8, infer_hw=(512, 384), version=1,
    ),
    "nepmatte_l1": NepMatteConfig(
        name="nepmatte_l1", encoder="mobilenetv4_conv_large.e600_r384_in1k", dec_ch=(192, 128, 96, 64), fuse_depth=2,
        detail_ch=24, full_ch=12, full_dense=True, infer_hw=(768, 576), version=1,
    ),
    "nepmatte_l0": NepMatteConfig(
        name="nepmatte_l0", encoder="mobilenetv4_conv_medium.e500_r256_in1k", dec_ch=(160, 112, 80, 56), fuse_depth=2,
        detail_ch=24, full_ch=12, full_dense=True, infer_hw=(640, 480), version=1,
    ),
    # --- v2 flagship presets (PyramidContext + boundary-aware full-res head) ---
    "nepmatte_v2_s1": NepMatteConfig(
        name="nepmatte_v2_s1", encoder="mobilenetv4_conv_small.e2400_r224_in1k", dec_ch=(96, 64, 48, 32), fuse_depth=1,
        detail_ch=16, full_ch=10, infer_hw=(512, 384), version=2,
    ),
    "nepmatte_v2_s2": NepMatteConfig(
        name="nepmatte_v2_s2", encoder="mobilenetv4_conv_medium.e500_r256_in1k", dec_ch=(128, 96, 64, 48), fuse_depth=2,
        detail_ch=20, full_ch=12, infer_hw=(512, 384), version=2,
    ),
    "nepmatte_v2_l1": NepMatteConfig(
        name="nepmatte_v2_l1", encoder="mobilenetv4_conv_large.e600_r384_in1k", dec_ch=(192, 128, 96, 64), fuse_depth=2,
        detail_ch=24, full_ch=14, full_dense=True, drop_path=0.05, infer_hw=(768, 576), version=2,
    ),
    "nepmatte_v2_pro": NepMatteConfig(
        name="nepmatte_v2_pro", encoder="convnext_small.fb_in22k_ft_in1k_384", dec_ch=(256, 160, 96, 64), fuse_depth=2,
        detail_ch=32, full_ch=16, full_dense=True, drop_path=0.1, infer_hw=(768, 576), version=2,
    ),
    # --- v3 ultra flagship preset (ConvNeXt-Base IN22k->IN1k 384, wider decoder & detail stem) ---
    "nepmatte_v3_ultra": NepMatteConfig(
        name="nepmatte_v3_ultra", encoder="convnext_base.fb_in22k_ft_in1k_384", dec_ch=(320, 192, 128, 80), fuse_depth=2,
        detail_ch=40, full_ch=20, full_dense=True, drop_path=0.15, infer_hw=(768, 576), version=2,
    ),
    # --- v4 DINOv2 Dual-Stream Breakthrough presets (142M-image self-supervised DINOv2 + full-res CNN detail) ---
    "nepmatte_v4_dinov2_s": NepMatteConfig(
        name="nepmatte_v4_dinov2_s",
        encoder="dinov2_dual:vit_small_patch14_reg4_dinov2:mobilenetv4_conv_small.e2400_r224_in1k",
        dec_ch=(192, 128, 96, 64), fuse_depth=2, detail_ch=24, full_ch=14, full_dense=True,
        drop_path=0.10, infer_hw=(768, 576), version=2,
    ),
    "nepmatte_v4_dinov2_b": NepMatteConfig(
        name="nepmatte_v4_dinov2_b",
        encoder="dinov2_dual:vit_base_patch14_reg4_dinov2:mobilenetv4_conv_medium.e500_r256_in1k",
        dec_ch=(256, 160, 96, 64), fuse_depth=2, detail_ch=32, full_ch=16, full_dense=True,
        drop_path=0.12, infer_hw=(768, 576), version=2,
    ),
}


def build(name_or_cfg, pretrained: Optional[bool] = None) -> NepMatte:
    cfg = PRESETS[name_or_cfg] if isinstance(name_or_cfg, str) else name_or_cfg
    if pretrained is not None:
        cfg = NepMatteConfig.from_dict({**cfg.to_dict(), "pretrained": pretrained})
    return NepMatte(cfg)


def count_params(m: nn.Module) -> float:
    return sum(p.numel() for p in m.parameters()) / 1e6
