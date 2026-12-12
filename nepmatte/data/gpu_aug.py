"""All-GPU compositing + augmentation for ID-photo matting.

Input : uint8 [B,Hs,Ws,4] (photo RGB + alpha) from an RGBAStore, plus a resident background bank.
Output: dict(img, alpha, fg, bg)  float32 in 0..1 at (out_h, out_w).

Key ideas
  * true foreground colours are recovered with Blur-Fusion (Forte & Pitie 2021) on the GPU, so compositing on a
    new background has no colour fringe from the original background;
  * ID-photo reality: flat/gradient studio backgrounds (white/blue/red...), school-yard/wall photos, camouflage
    backgrounds close to the clothing/hair colour, *other people behind the subject* (alpha target 0), phone-camera
    degradations (noise, defocus, down-up blur, white-balance/exposure errors, vignette);
  * v2 hard-case upgrades: realistic 4:2:0 chroma-subsampled messaging-app JPEG artifacts, stronger dark-on-dark
    coverage, occasional extreme edge-crop shifts, and directional motion blur;
  * 'real' mode: keep the untouched photo (zoom-in only) so the net also sees genuine capture conditions.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

PALETTE = torch.tensor(
    [
        [1.0, 1.0, 1.0], [0.96, 0.96, 0.96], [0.05, 0.28, 0.75], [0.35, 0.62, 0.92], [0.80, 0.08, 0.10],
        [0.62, 0.62, 0.65], [0.15, 0.55, 0.30], [0.95, 0.85, 0.30], [0.0, 0.0, 0.0],
    ]
)


def box_blur(x: torch.Tensor, k: int) -> torch.Tensor:
    """Separable box blur with replicate padding (cheap for large k)."""
    if k <= 1:
        return x
    p = k // 2
    x = F.pad(x, (p, p, p, p), mode="replicate")
    return F.avg_pool2d(F.avg_pool2d(x, (k, 1), 1), (1, k), 1)


def gauss_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    r = max(1, int(3 * sigma))
    t = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
    k = torch.exp(-(t**2) / (2 * sigma**2))
    k = k / k.sum()
    c = x.shape[1]
    x = F.pad(x, (r, r, r, r), mode="replicate")
    x = F.conv2d(x, k.view(1, 1, 1, -1).repeat(c, 1, 1, 1), groups=c)
    return F.conv2d(x, k.view(1, 1, -1, 1).repeat(c, 1, 1, 1), groups=c)


def _bf(img, F_, B_, a, r):
    ba = box_blur(a, r)
    bF = box_blur(F_ * a, r) / (ba + 1e-5)
    bB = box_blur(B_ * (1 - a), r) / ((1 - ba) + 1e-5)
    Fn = bF + a * (img - a * bF - (1 - a) * bB)
    return Fn.clamp(0, 1), bB


def estimate_foreground(img: torch.Tensor, a: torch.Tensor, r1: int = 31, r2: int = 5) -> torch.Tensor:
    """Blur-Fusion foreground estimate. img [B,3,H,W] 0..1, a [B,1,H,W]."""
    F1, bB = _bf(img, img, img, a, r1)
    return _bf(img, F1, bB, a, r2)[0]


@dataclass
class AugConfig:
    p_flat: float = 0.32  # flat / gradient studio background
    p_camo: float = 0.08  # background close to subject colours
    p_distract: float = 0.22  # another person behind the subject
    p_real: float = 0.25  # untouched photo (zoom-in only)
    p_defocus_bg: float = 0.4
    scale: Tuple[float, float] = (0.75, 1.80)  # >1 => subject smaller (hard-case suite: far subjects)
    rot_deg: float = 28.0  # tilted phones / heads (hard-case suite: tilted_28deg)
    shift: float = 0.24
    p_edge_crop: float = 0.10  # occasional heavy horizontal shift so edge-cropped subjects stay sharp
    p_flip: float = 0.5
    noise_max: float = 0.05
    p_degrade: float = 0.6
    p_downup: float = 0.3
    # --- hard-case additions (driven by scripts/hard_eval.py findings) ---
    p_lowcon: float = 0.11  # white-on-white / dark-on-dark studio wall, subject pulled towards the wall tone
    p_motion: float = 0.12  # hand-shake motion blur
    p_lowlight: float = 0.12  # dim exposure + strong sensor noise
    p_lowcon_dark: float = 0.55  # share of low-contrast samples that use a DARK wall (rest: white wall)
    p_lowres: float = 0.15  # messaging-app style: tiny downscale + 4:2:0 chroma + banding + 8x8 blockiness



# Standard JPEG 8x8 luminance & chrominance quantization tables + orthonormal DCT-II matrix
_JPEG_QY = torch.tensor([
    [16,11,10,16,24,40,51,61],[12,12,14,19,26,58,60,55],
    [14,13,16,24,40,57,69,56],[14,17,22,29,51,87,80,62],
    [18,22,37,56,68,109,103,77],[24,35,55,64,81,104,113,92],
    [49,64,78,87,103,121,120,101],[72,92,95,98,112,100,103,99],
], dtype=torch.float32)
_JPEG_QC = torch.tensor([
    [17,18,24,47,99,99,99,99],[18,21,26,66,99,99,99,99],
    [24,26,56,99,99,99,99,99],[47,66,99,99,99,99,99,99],
    [99,99,99,99,99,99,99,99],[99,99,99,99,99,99,99,99],
    [99,99,99,99,99,99,99,99],[99,99,99,99,99,99,99,99],
], dtype=torch.float32)
_u = torch.arange(8, dtype=torch.float32)
_DCT8 = torch.cos((2.0 * _u[None, :] + 1.0) * _u[:, None] * (math.pi / 16.0)) * 0.5
_DCT8[0, :] *= 1.0 / math.sqrt(2.0)


def _dct_jpeg_8x8(rgb01: torch.Tensor, quality: float) -> torch.Tensor:
    """Fast GPU-batched 8x8 DCT JPEG simulator (YCbCr 4:2:0 + standard Q-table quantization)."""
    dev, dt = rgb01.device, rgb01.dtype
    b, _, h, w = rgb01.shape
    ph = (8 - h % 8) % 8
    pw = (8 - w % 8) % 8
    x = F.pad(rgb01.float(), (0, pw, 0, ph), mode="replicate") * 255.0
    hp, wp = x.shape[-2:]
    y = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3] - 128.0
    cb = -0.168736 * x[:, 0:1] - 0.331264 * x[:, 1:2] + 0.5 * x[:, 2:3]
    cr = 0.5 * x[:, 0:1] - 0.418688 * x[:, 1:2] - 0.081312 * x[:, 2:3]
    # 4:2:0 chroma subsampling
    ch_hw = (max(8, (hp // 16) * 8), max(8, (wp // 16) * 8))
    cb = F.interpolate(F.interpolate(cb, size=ch_hw, mode="area"), size=(hp, wp), mode="bilinear", align_corners=False)
    cr = F.interpolate(F.interpolate(cr, size=ch_hw, mode="area"), size=(hp, wp), mode="bilinear", align_corners=False)
    scale = (5000.0 / max(quality, 1.0)) if quality < 50.0 else (200.0 - 2.0 * min(quality, 99.0))
    qy = ((_JPEG_QY.to(dev) * scale + 50.0) / 100.0).clamp(1.0, 255.0)
    qc = ((_JPEG_QC.to(dev) * scale + 50.0) / 100.0).clamp(1.0, 255.0)
    dct = _DCT8.to(dev)

    def _qplane(pl: torch.Tensor, qmat: torch.Tensor) -> torch.Tensor:
        blocks = pl.view(b, hp // 8, 8, wp // 8, 8).permute(0, 1, 3, 2, 4)
        coeff = torch.matmul(torch.matmul(dct, blocks), dct.t())
        qcoeff = torch.round(coeff / qmat) * qmat
        rec = torch.matmul(torch.matmul(dct.t(), qcoeff), dct)
        return rec.permute(0, 1, 3, 2, 4).reshape(b, 1, hp, wp)

    yq = _qplane(y, qy) + 128.0
    cbq = _qplane(cb, qc)
    crq = _qplane(cr, qc)
    r = yq + 1.402 * crq
    g = yq - 0.344136 * cbq - 0.714136 * crq
    bl = yq + 1.772 * cbq
    out = torch.cat([r, g, bl], 1)[:, :, :h, :w].clamp(0.0, 255.0) / 255.0
    return out.to(dt)


class GPUCompositor:
    def __init__(self, bank_u8: torch.Tensor, out_hw: Tuple[int, int], cfg: Optional[AugConfig] = None, seed: int = 0):
        self.bank = bank_u8  # [Nb,3,Hb,Wb] uint8 on device
        self.dev = bank_u8.device
        self.out_hw = out_hw
        self.cfg = cfg or AugConfig()
        self.g = torch.Generator(device=self.dev)
        self.g.manual_seed(seed)
        self.palette = PALETTE.to(self.dev)

    # ---- random helpers (all through one generator => reproducible eval) --------------------------------
    def u(self, b: int, lo: float = 0.0, hi: float = 1.0, *shape) -> torch.Tensor:
        return torch.rand((b, *shape), device=self.dev, generator=self.g) * (hi - lo) + lo

    def coin(self, b: int, p: float) -> torch.Tensor:
        return torch.rand(b, device=self.dev, generator=self.g) < p

    # ---- geometry ------------------------------------------------------------------------------------
    def _theta(self, b, scale, rot_deg, shift, flip_p, h, w):
        s = scale
        ang = (self.u(b, -1, 1) * rot_deg) * math.pi / 180.0
        c, sn = torch.cos(ang), torch.sin(ang)
        flip = torch.where(self.coin(b, flip_p), -1.0, 1.0).to(self.dev)
        th = torch.zeros(b, 2, 3, device=self.dev)
        th[:, 0, 0] = s * c * flip
        th[:, 0, 1] = -s * sn * (h / w)
        th[:, 1, 0] = s * sn * (w / h) * flip
        th[:, 1, 1] = s * c
        th[:, 0, 2] = shift[:, 0]
        th[:, 1, 2] = shift[:, 1]
        return th

    def _warp(self, x: torch.Tensor, th: torch.Tensor, mode="bilinear", pad="zeros") -> torch.Tensor:
        grid = F.affine_grid(th, (x.shape[0], x.shape[1], *self.out_hw), align_corners=False)
        return F.grid_sample(x, grid, mode=mode, padding_mode=pad, align_corners=False)

    # ---- backgrounds -----------------------------------------------------------------------------------
    def _bank_bg(self, b: int, idx: Optional[torch.Tensor] = None) -> torch.Tensor:
        nb = self.bank.shape[0]
        if idx is None:
            idx = torch.randint(0, nb, (b,), device=self.dev, generator=self.g)
        bg = self.bank[idx].float() / 255.0
        th = self._theta(b, self.u(b, 0.45, 1.0), 6.0, self.u(b, -0.4, 0.4, 2), 0.5, *self.out_hw)
        return self._warp(bg, th, pad="reflection")

    def _flat_bg(self, b: int) -> torch.Tensor:
        h, w = self.out_hw
        pick = torch.randint(0, len(self.palette), (b,), device=self.dev, generator=self.g)
        c0 = self.palette[pick] + self.u(b, -0.04, 0.04, 3)
        c1 = c0 + self.u(b, -0.25, 0.25, 3)
        ang = self.u(b, 0, 2 * math.pi)
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, h, device=self.dev), torch.linspace(-1, 1, w, device=self.dev), indexing="ij")
        t = (xx[None] * torch.cos(ang)[:, None, None] + yy[None] * torch.sin(ang)[:, None, None]) * 0.5 + 0.5
        grad_on = self.coin(b, 0.5).float()[:, None, None]
        t = t * grad_on
        bg = c0[:, :, None, None] * (1 - t[:, None]) + c1[:, :, None, None] * t[:, None]
        return bg.clamp(0, 1)

    # ---- main ------------------------------------------------------------------------------------------
    @torch.no_grad()
    def __call__(self, rgba_u8: torch.Tensor, train: bool = True, bg_index: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        cfg, dev = self.cfg, self.dev
        b = rgba_u8.shape[0]
        h, w = self.out_hw
        x = rgba_u8.to(dev, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
        rgb, a = x[:, :3], x[:, 3:]
        Fg = estimate_foreground(rgb, a, r1=max(5, (rgb.shape[-1] // 12) | 1), r2=5)

        real = self.coin(b, cfg.p_real) if train else torch.zeros(b, dtype=torch.bool, device=dev)
        lo, hi = cfg.scale if train else (1.0, 1.0)
        sc = torch.where(real, self.u(b, 0.78, 1.0), self.u(b, lo, hi))
        shift_amp = torch.where(real, (1 - sc).clamp_min(0), torch.full_like(sc, cfg.shift if train else 0.0))
        shift = (self.u(b, -1, 1, 2)) * shift_amp[:, None]
        if train and cfg.p_edge_crop > 0:
            ec = self.coin(b, cfg.p_edge_crop) & (~real)
            if ec.any():
                ec_x = self.u(b, -1, 1).sign() * self.u(b, 0.35, 0.52)
                shift[:, 0] = torch.where(ec, ec_x, shift[:, 0])
        rot = cfg.rot_deg if train else 0.0
        th = self._theta(b, sc, rot, shift, cfg.p_flip if train else 0.0, h, w)
        th_real = th.clone()
        th_real[:, 0, 1] = 0.0
        th_real[:, 1, 0] = 0.0
        th_real[:, 0, 0] = th[:, 0, 0].sign() * sc
        th_real[:, 1, 1] = sc
        th = torch.where(real[:, None, None], th_real, th)

        pre = torch.cat([Fg * a, a], 1)  # premultiplied sampling avoids colour fringes at the border
        warped = self._warp(pre, th)
        a_w = warped[:, 3:].clamp(0, 1)
        F_w = (warped[:, :3] / (a_w + 1e-4)).clamp(0, 1) * (a_w > 1e-3).float()
        rgb_w = self._warp(rgb, th, pad="border")

        # --- background ------------------------------------------------------------------------------
        bg = self._bank_bg(b, bg_index)
        if train:
            flat = self._flat_bg(b)
            m = self.coin(b, cfg.p_flat).float()[:, None, None, None]
            bg = flat * m + bg * (1 - m)
            dz = self.coin(b, cfg.p_defocus_bg).float()[:, None, None, None] * (1 - m)
            bg = bg * (1 - dz) + box_blur(box_blur(bg, 15), 15) * dz
            camo = self.coin(b, cfg.p_camo).float()[:, None, None, None]
            mean_c = (F_w * a_w).flatten(2).sum(2) / a_w.flatten(2).sum(2).clamp_min(1.0)
            camo_bg = (mean_c[:, :, None, None] + self.u(b, -0.12, 0.12, 3)[:, :, None, None]) * 0.7 + gauss_blur(bg, 4.0) * 0.3
            bg = bg * (1 - camo) + camo_bg.clamp(0, 1) * camo
            # distractor people behind the main subject (their alpha is NOT part of the target)
            dm = self.coin(b, cfg.p_distract)
            if dm.any():
                n_idx = torch.roll(torch.arange(b, device=dev), 1)
                th_d = self._theta(b, self.u(b, 1.4, 2.4), 8.0, self.u(b, -1, 1, 2).sign() * self.u(b, 0.55, 0.95, 2), 0.5, h, w)
                th_d[:, 1, 2] = th_d[:, 1, 2] * 0.5
                wd = self._warp(torch.cat([Fg[n_idx] * a[n_idx], a[n_idx]], 1), th_d)
                ad = wd[:, 3:].clamp(0, 1) * dm.float()[:, None, None, None]
                Fd = (wd[:, :3] / (wd[:, 3:] + 1e-4)).clamp(0, 1)
                bg = Fd * ad + bg * (1 - ad)

        if train and cfg.p_lowcon > 0:
            lc = self.coin(b, cfg.p_lowcon).float()[:, None, None, None]
            is_white = self.coin(b, 1.0 - cfg.p_lowcon_dark).float()
            tone = (is_white * 0.91 + 0.04)[:, None, None, None]
            k = self.u(b, 0.25, 0.55, 1, 1, 1) * lc
            F_w = F_w * (1 - k) + tone * k
            bg = bg * (1 - lc) + tone.expand_as(bg) * lc

        # slight independent colour shifts so fg/bg are not trivially matched
        if train:
            F_w = self._color(F_w, 0.5)
            bg = self._color(bg, 0.6)

        comp = a_w * F_w + (1 - a_w) * bg
        realm = real.float()[:, None, None, None]
        img = comp * (1 - realm) + rgb_w * realm
        if train:
            img = self._degrade(img)
        return {"img": img.clamp(0, 1), "alpha": a_w, "fg": F_w, "bg": bg}

    def _color(self, x: torch.Tensor, strength: float) -> torch.Tensor:
        b = x.shape[0]
        gain = 1 + self.u(b, -0.18, 0.18, 1, 1, 1) * strength
        wb = 1 + self.u(b, -0.08, 0.08, 3, 1, 1) * strength
        gamma = torch.exp(self.u(b, -0.25, 0.25, 1, 1, 1) * strength)
        sat = 1 + self.u(b, -0.3, 0.3, 1, 1, 1) * strength
        x = (x.clamp(1e-4, 1) ** gamma) * gain * wb
        gray = x.mean(1, keepdim=True)
        return (gray + (x - gray) * sat).clamp(0, 1)

    def _degrade(self, img: torch.Tensor) -> torch.Tensor:
        cfg, b = self.cfg, img.shape[0]
        on = self.coin(b, cfg.p_degrade).float()[:, None, None, None]
        # defocus / low-quality lens
        sig = float(self.u(1, 0.3, 1.6).item())
        img = img * (1 - on * 0.5) + gauss_blur(img, sig) * (on * 0.5) if sig > 0 else img
        # down-up resampling (cheap sensors, messaging-app recompression)
        du = self.coin(b, cfg.p_downup).float()[:, None, None, None]
        f = float(self.u(1, 0.45, 0.85).item())
        small = F.interpolate(img, scale_factor=f, mode="bilinear", align_corners=False, antialias=True)
        up = F.interpolate(small, size=img.shape[-2:], mode="bilinear", align_corners=False)
        img = img * (1 - du) + up * du
        # sensor noise (low light)
        nz = self.u(b, 0, cfg.noise_max, 1, 1, 1) * on
        img = img + torch.randn(img.shape, device=self.dev, generator=self.g) * nz
        # ---- hard-case degradations -----------------------------------------------------------------
        if cfg.p_motion > 0:
            m = self.coin(b, cfg.p_motion).float()[:, None, None, None]
            k = int(torch.randint(7, 24, (1,), device=self.dev, generator=self.g).item()) | 1
            p = k // 2
            mode_dir = int(torch.randint(0, 3, (1,), device=self.dev, generator=self.g).item())
            if mode_dir == 0:
                mb = F.avg_pool2d(F.pad(img, (p, p, 0, 0), mode="replicate"), (1, k), 1)
            elif mode_dir == 1:
                mb = F.avg_pool2d(F.pad(img, (0, 0, p, p), mode="replicate"), (k, 1), 1)
            else:
                ker = torch.eye(k, device=self.dev, dtype=img.dtype) / k
                if bool(self.coin(1, 0.5).item()):
                    ker = ker.flip(1)
                ker = ker.view(1, 1, k, k).repeat(3, 1, 1, 1)
                mb = F.conv2d(F.pad(img, (p, p, p, p), mode="replicate"), ker, groups=3)
            img = img * (1 - m) + mb * m
        if cfg.p_lowlight > 0:
            m = self.coin(b, cfg.p_lowlight).float()[:, None, None, None]
            dark = img.clamp(1e-4, 1) ** self.u(b, 1.2, 1.8, 1, 1, 1) * self.u(b, 0.38, 0.75, 1, 1, 1)
            dark = dark + torch.randn(img.shape, device=self.dev, generator=self.g) * self.u(b, 0.03, 0.09, 1, 1, 1)
            img = img * (1 - m) + dark * m
        if cfg.p_lowres > 0:
            m = self.coin(b, cfg.p_lowres).float()[:, None, None, None]
            f = float(self.u(1, 0.20, 0.45).item())
            small = F.interpolate(img, scale_factor=f, mode="bilinear", align_corners=False, antialias=True)
            q = float(self.u(1, 14.0, 52.0).item())
            small = _dct_jpeg_8x8(small, quality=q)
            lr = F.interpolate(small, size=img.shape[-2:], mode="bilinear", align_corners=False)
            img = img * (1 - m) + lr * m
        # global exposure + vignette
        h, w = img.shape[-2:]
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, h, device=self.dev), torch.linspace(-1, 1, w, device=self.dev), indexing="ij")
        vig = 1 - self.u(b, 0, 0.25, 1, 1, 1) * on * (xx**2 + yy**2)[None, None] * 0.5
        return (img * vig * (1 + self.u(b, -0.12, 0.12, 1, 1, 1) * on)).clamp(0, 1)
