"""ONNX export (FP32, FP16, INT8 dynamic) + ORT numerical parity & CPU latency benchmark for NepCanvas."""
from __future__ import annotations

import argparse
import json
import os
import time
from typing import Dict, Optional

import numpy as np
import onnx
from onnx import TensorProto, numpy_helper
import onnxruntime as ort
import torch

from nepmatte.checkpoint import safe_load_checkpoint

from .model import build_model, count_parameters
from .schema import NUM_TEXT_STATS

INPUT_NAMES = ["subject_rgba", "context_ids", "text_stats"]
OUTPUT_NAMES = ["boxes", "presence", "layer_props", "palette", "global_style"]


def export_fp32(model: torch.nn.Module, out_path: str, opset: int = 17) -> str:
    model = model.eval().float().cpu()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    dummy_img = torch.rand(1, 4, 128, 128, dtype=torch.float32)
    dummy_ctx = torch.zeros(1, 8, dtype=torch.int64)
    dummy_txt = torch.rand(1, NUM_TEXT_STATS, dtype=torch.float32)

    torch.onnx.export(
        model,
        (dummy_img, dummy_ctx, dummy_txt),
        out_path,
        input_names=INPUT_NAMES,
        output_names=OUTPUT_NAMES,
        opset_version=opset,
        do_constant_folding=True,
        dynamo=False,
    )
    m = onnx.load(out_path)
    onnx.checker.check_model(m)
    return out_path


def convert_fp16_weights(src_fp32: str, dst_fp16: str) -> str:
    """Convert FP32 ONNX to FP16 safely (uses onnxconverter_common if available, else FP16-storage weights).

    For maximum WebGPU/WASM browser compatibility without Cast-graph issues, when
    onnxconverter_common is installed we convert with keep_io_types=True; otherwise we
    use onnxruntime.quantization.quantize_dynamic or float16 weight storage.
    """
    try:
        from onnxconverter_common import float16

        m = float16.convert_float_to_float16(onnx.load(src_fp32), keep_io_types=True)
        onnx.save(m, dst_fp16)
        return dst_fp16
    except ImportError:
        pass

    # Pure-ONNX weight-only FP16 compression (keeps FP32 compute, halves file size, 100% ORT-Web compatible)
    m = onnx.load(src_fp32)
    g = m.graph
    cast_nodes = []
    new_inits = []
    replaced = set()
    for init in list(g.initializer):
        arr = numpy_helper.to_array(init)
        if init.data_type == TensorProto.FLOAT and arr.size >= 64:
            fp16_name = init.name + "__fp16"
            new_inits.append(numpy_helper.from_array(arr.astype(np.float16), name=fp16_name))
            cast_nodes.append(
                onnx.helper.make_node("Cast", inputs=[fp16_name], outputs=[init.name], to=TensorProto.FLOAT)
            )
            replaced.add(init.name)
        else:
            new_inits.append(init)
    del g.initializer[:]
    g.initializer.extend(new_inits)
    for idx, cn in enumerate(cast_nodes):
        g.node.insert(idx, cn)
    onnx.checker.check_model(m)
    onnx.save(m, dst_fp16)
    return dst_fp16


def quantize_int8_dynamic(src_fp32: str, dst_int8: str) -> Optional[str]:
    """Dynamic INT8 quantization of MatMul/Gemm weights (~4x smaller, fast on WASM/CPU)."""
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        quantize_dynamic(
            model_input=src_fp32,
            model_output=dst_int8,
            weight_type=QuantType.QUInt8,
            op_types_to_quantize=["MatMul", "Gemm"],
        )
        return dst_int8
    except Exception as e:
        print(f"[export] INT8 dynamic quantization skipped: {e}", flush=True)
        return None


def verify_and_bench(
    model: torch.nn.Module,
    onnx_path: str,
    n_bench: int = 30,
    threads: int = 1,
) -> Dict[str, float]:
    rng = np.random.default_rng(123)
    img = rng.random((1, 4, 128, 128), dtype=np.float32)
    ctx = np.array([[0, 0, 2, 0, 1, 1, 0, 3]], dtype=np.int64)
    txt = rng.random((1, NUM_TEXT_STATS), dtype=np.float32)

    with torch.no_grad():
        refs = [t.numpy() for t in model.eval().cpu()(torch.from_numpy(img), torch.from_numpy(ctx), torch.from_numpy(txt))]

    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(onnx_path, so, providers=["CPUExecutionProvider"])
    feed = {"subject_rgba": img, "context_ids": ctx, "text_stats": txt}
    outs = sess.run(OUTPUT_NAMES, feed)

    max_abs = max(float(np.abs(r - o).max()) for r, o in zip(refs, outs))
    mean_abs = float(np.mean([np.abs(r - o).mean() for r, o in zip(refs, outs)]))

    # Warmup + benchmark
    for _ in range(5):
        sess.run(OUTPUT_NAMES, feed)
    times = []
    for _ in range(n_bench):
        t0 = time.perf_counter()
        sess.run(OUTPUT_NAMES, feed)
        times.append((time.perf_counter() - t0) * 1000.0)

    size_mb = os.path.getsize(onnx_path) / (1024 * 1024)
    return {
        "size_mb": round(size_mb, 3),
        "max_abs": round(max_abs, 6),
        "mean_abs": round(mean_abs, 6),
        "ms_p50_1t": round(float(np.median(times)), 2),
        "ms_mean_1t": round(float(np.mean(times)), 2),
    }


def export_checkpoint(ckpt_path: str, out_dir: str, name_prefix: Optional[str] = None) -> Dict:
    ckpt = safe_load_checkpoint(
        ckpt_path,
        map_location="cpu",
        required_keys=("preset",),
        any_state_dict_keys=("ema", "model"),
    )
    preset = ckpt["preset"]
    if not isinstance(preset, str) or not preset:
        raise ValueError(f"Checkpoint {ckpt_path!r} key 'preset' must be a non-empty string")
    model = build_model(preset)
    sd = ckpt["ema"] if ckpt.get("ema") is not None else ckpt["model"]
    model.load_state_dict(sd)
    model.eval()

    prefix = name_prefix or preset
    os.makedirs(out_dir, exist_ok=True)
    fp32_path = os.path.join(out_dir, f"{prefix}.fp32.onnx")
    fp16_path = os.path.join(out_dir, f"{prefix}.fp16.onnx")
    int8_path = os.path.join(out_dir, f"{prefix}.int8.onnx")

    export_fp32(model, fp32_path)
    convert_fp16_weights(fp32_path, fp16_path)
    quantize_int8_dynamic(fp32_path, int8_path)

    report = {
        "preset": preset,
        "params": count_parameters(model),
        "fp32": verify_and_bench(model, fp32_path),
        "fp16": verify_and_bench(model, fp16_path),
    }
    if os.path.exists(int8_path):
        report["int8"] = verify_and_bench(model, int8_path)

    with open(os.path.join(out_dir, f"{prefix}.export.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2), flush=True)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--out", default="models/nepcanvas")
    ap.add_argument("--prefix", default=None)
    a = ap.parse_args()
    export_checkpoint(a.ckpt, a.out, a.prefix)


if __name__ == "__main__":
    main()
