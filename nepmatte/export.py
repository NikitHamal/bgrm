"""ONNX export (+fp16, +static int8 QDQ) with numerical parity checks.

The exported graph takes `image` float32 [1,3,H,W] with RGB in 0..255 (ImageNet normalisation is baked in) and
returns `alpha` float32 [1,1,H,W] in 0..1. Fixed shapes on purpose: mobile delegates (NNAPI/XNNPACK/CoreML)
and WebGPU/WASM EPs optimise best on static shapes. Export one file per deployment resolution.
"""
from __future__ import annotations

import argparse
import json
import os
from typing import Dict, Iterable, Optional, Tuple

import numpy as np
import torch

from .models import load_checkpoint


def export_onnx(model: torch.nn.Module, path: str, hw: Tuple[int, int], opset: int = 17) -> str:
    model = model.eval().float().cpu()
    for _m in model.modules():
        if hasattr(_m, 'fused_attn'):
            _m.fused_attn = False
    # Pre-bake DINOv2 ViT pos_embed to static dino_hw grid so ONNX never traces bicubic_aa
    enc = getattr(model, 'encoder', None)
    if enc is not None and hasattr(enc, 'vit') and hasattr(enc, 'dino_hw'):
        vit = enc.vit
        if getattr(vit, 'dynamic_img_size', False):
            from timm.layers import resample_abs_pos_embed
            gh = enc.dino_hw[0] // vit.patch_embed.patch_size[0]
            gw = enc.dino_hw[1] // vit.patch_embed.patch_size[1]
            with torch.no_grad():
                new_pe = resample_abs_pos_embed(
                    vit.pos_embed,
                    new_size=(gh, gw),
                    old_size=vit.patch_embed.grid_size,
                    num_prefix_tokens=0 if vit.no_embed_class else vit.num_prefix_tokens,
                    interpolation=getattr(vit, 'pos_embed_interp', 'bicubic'),
                    antialias=True,
                )
                vit.pos_embed = torch.nn.Parameter(new_pe)
                vit.patch_embed.img_size = enc.dino_hw
                vit.patch_embed.grid_size = (gh, gw)
                vit.patch_embed.num_patches = gh * gw
                vit.dynamic_img_size = False
                vit.patch_embed.dynamic_img_size = False
                vit.patch_embed.flatten = True
                vit.patch_embed.strict_img_size = False
    dummy = torch.rand(1, 3, *hw) * 255.0
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.onnx.export(
        model, (dummy,), path, input_names=["image"], output_names=["alpha"], opset_version=opset,
        do_constant_folding=True, dynamo=False,
    )
    import onnx

    onnx.checker.check_model(onnx.load(path))
    return path


def ort_session(path: str, threads: int = 0):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])


def parity(model: torch.nn.Module, onnx_path: str, hw: Tuple[int, int]) -> Dict[str, float]:
    x = torch.rand(2, 3, *hw)[:1] * 255.0
    with torch.no_grad():
        ref = model.eval().cpu()(x).numpy()
    sess = ort_session(onnx_path, 1)
    out = sess.run(None, {"image": x.numpy()})[0]
    d = np.abs(ref - out)
    return {"max_abs": float(d.max()), "mean_abs": float(d.mean())}


def to_fp16(src: str, dst: str) -> Optional[str]:
    try:
        import onnx
        from onnxconverter_common import float16
    except ImportError:
        return None
    m = float16.convert_float_to_float16(onnx.load(src), keep_io_types=True)
    onnx.save(m, dst)
    return dst


class _Calib:
    def __init__(self, arrays: Iterable[np.ndarray]):
        self.it = iter(arrays)

    def get_next(self):
        try:
            return {"image": next(self.it)}
        except StopIteration:
            return None


def calib_arrays(store_prefix: str, hw: Tuple[int, int], n: int = 64):
    from .data.store import RGBAStore
    import cv2

    st = RGBAStore(store_prefix)
    rng = np.random.default_rng(0)
    out = []
    for i in rng.choice(st.n, min(n, st.n), replace=False):
        im = np.asarray(st.arr[i][..., :3])
        im = cv2.resize(im, (hw[1], hw[0]), interpolation=cv2.INTER_AREA)
        out.append(im.transpose(2, 0, 1)[None].astype(np.float32))
    return out


def degrade_arrays(arrays, seed: int = 1):
    """Hard-input variants (low light + sensor noise, motion blur, messaging-app low-res/JPEG, dim wall) of 0..255 NCHW arrays.

    Used both to widen the int8 calibration ranges and to *gate* int8 artefacts: an int8 file that matches fp32 on clean
    photos but collapses on difficult ones (found for S0 in the CPU stress suite) must never be shipped."""
    import cv2

    rng = np.random.default_rng(seed)
    out = []
    for i, a in enumerate(arrays):
        x = a[0].transpose(1, 2, 0).astype(np.float32)
        k = i % 4
        if k == 0:  # low light + noise
            x = (np.clip(x / 255, 1e-4, 1) ** 1.5 * 0.45) * 255 + rng.normal(0, 14, x.shape)
        elif k == 1:  # motion blur
            x = cv2.filter2D(x, -1, np.full((1, 17), 1 / 17, np.float32), borderType=cv2.BORDER_REPLICATE)
        elif k == 2:  # messaging low-res + JPEG q22
            h, w = x.shape[:2]
            sm = cv2.resize(x, (max(8, int(w * 0.3)), max(8, int(h * 0.3))), interpolation=cv2.INTER_AREA).clip(0, 255).astype(np.uint8)
            sm = cv2.imdecode(cv2.imencode(".jpg", sm[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 22])[1], 1)[..., ::-1]
            x = cv2.resize(sm, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        else:  # dim / low-contrast wall
            x = (np.clip(x / 255, 1e-4, 1) ** 1.8 * 0.8) * 255
        out.append(np.ascontiguousarray(x.clip(0, 255).transpose(2, 0, 1)[None], dtype=np.float32))
    return out


def int8_gate(fp32_path: str, int8_path: str, arrays, max_mean: float = 2.0, max_p95: float = 6.0) -> dict:
    """Compare int8 vs fp32 alpha (0..255 scale) on clean + degraded inputs. Returns metrics + `ok`."""
    import onnxruntime as ort

    f = ort.InferenceSession(fp32_path, providers=["CPUExecutionProvider"])
    q = ort.InferenceSession(int8_path, providers=["CPUExecutionProvider"])
    d = []
    for x in list(arrays) + degrade_arrays(arrays):
        d.append(float(np.abs(f.run(None, {"image": x})[0] - q.run(None, {"image": x})[0]).mean() * 255))
    r = {"mean_abs_diff": float(np.mean(d)), "p95_abs_diff": float(np.percentile(d, 95)), "n": len(d)}
    r["ok"] = bool(r["mean_abs_diff"] <= max_mean and r["p95_abs_diff"] <= max_p95)
    return r


def quantize_int8(src: str, dst: str, arrays, percentile: float = 99.999, method: str = "Percentile") -> Optional[str]:
    from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    pre = src.replace(".onnx", ".pre.onnx")
    try:
        quant_pre_process(src, pre, skip_symbolic_shape=True)
    except Exception:
        pre = src
    quantize_static(
        pre, dst, _Calib(arrays), quant_format=QuantFormat.QDQ, per_channel=True,
        activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
        calibrate_method=getattr(CalibrationMethod, method), extra_options={"CalibPercentile": percentile} if method == "Percentile" else {},
    )
    if pre != src and os.path.exists(pre):
        os.remove(pre)
    return dst


def export_all(ckpt: str, out_dir: str, hw: Optional[Tuple[int, int]] = None, calib_store: Optional[str] = None, int8: bool = True) -> dict:
    model, _, cfg = load_checkpoint(ckpt, build_model=True)
    hw = hw or cfg.infer_hw
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.join(out_dir, f"{cfg.name}_{hw[0]}x{hw[1]}")
    info: dict = {"name": cfg.name, "hw": list(hw)}
    export_onnx(model, base + ".fp32.onnx", hw)
    info["parity"] = parity(model, base + ".fp32.onnx", hw)
    info["fp32_mb"] = os.path.getsize(base + ".fp32.onnx") / 2**20
    if to_fp16(base + ".fp32.onnx", base + ".fp16.onnx"):
        info["fp16_mb"] = os.path.getsize(base + ".fp16.onnx") / 2**20
    if int8 and calib_store and os.path.exists(calib_store + ".json"):
        try:
            clean = calib_arrays(calib_store, hw)
            calib = clean + degrade_arrays(clean[:32], seed=2)  # ranges must cover hard inputs too
            best = None
            for pct, meth in ((99.999, "Percentile"), (99.99, "Percentile"), (100.0, "MinMax")):  # keep the first that passes the gate
                quantize_int8(base + ".fp32.onnx", base + ".int8.onnx", calib, pct, meth)
                gate = int8_gate(base + ".fp32.onnx", base + ".int8.onnx", clean[:24])
                gate.update(method=meth, percentile=pct)
                info.setdefault("int8_trials", []).append(gate)
                if gate["ok"]:
                    best = gate
                    break
            if best:
                info["int8_mb"] = os.path.getsize(base + ".int8.onnx") / 2**20
                info["int8_gate"] = best
            else:  # never ship an int8 file that is unfaithful on hard inputs
                os.remove(base + ".int8.onnx")
                info["int8_rejected"] = "failed fp32-agreement gate on degraded inputs; use fp16/fp32"
        except Exception as e:  # keep fp32/fp16 deliverables even if quantisation fails
            info["int8_error"] = repr(e)
    json.dump(info, open(base + ".export.json", "w"), indent=2)
    print("EXPORT", json.dumps(info))
    return info


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--out", default="export")
    ap.add_argument("--hw", help="HxW override, e.g. 512x384")
    ap.add_argument("--calib", help="store prefix for int8 calibration")
    a = ap.parse_args()
    export_all(a.ckpt, a.out, tuple(int(v) for v in a.hw.split("x")) if a.hw else None, a.calib)
