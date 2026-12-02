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


def quantize_int8(src: str, dst: str, arrays) -> Optional[str]:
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
        calibrate_method=CalibrationMethod.Percentile, extra_options={"CalibPercentile": 99.999},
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
            quantize_int8(base + ".fp32.onnx", base + ".int8.onnx", calib_arrays(calib_store, hw))
            info["int8_mb"] = os.path.getsize(base + ".int8.onnx") / 2**20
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
