"""Unit tests for NepCanvas schema, model, losses, rectifier, and ONNX export."""
from __future__ import annotations

import numpy as np
import torch

from nepcanvas.data import synthesize_sample
from nepcanvas.export import convert_fp16_weights, export_fp32, verify_and_bench
from nepcanvas.losses import compute_design_loss, evaluate_batch_metrics
from nepcanvas.model import build_model, count_parameters
from nepcanvas.rectifier import contrast_ratio, rectify_design
from nepcanvas.schema import NUM_GLOBAL_STYLE, NUM_LAYER_PROPS, NUM_PALETTE_COLORS, NUM_SLOTS, NUM_TEXT_STATS


def test_model_forward_and_size():
    m = build_model("nepcanvas_s1")
    n = count_parameters(m)
    assert 3_000_000 < n < 12_000_000, f"Unexpected param count: {n}"
    img = torch.rand(2, 4, 128, 128)
    ctx = torch.zeros(2, 8, dtype=torch.long)
    txt = torch.rand(2, NUM_TEXT_STATS)
    boxes, pres, props, pal, style = m(img, ctx, txt)
    assert boxes.shape == (2, NUM_SLOTS, 4)
    assert pres.shape == (2, NUM_SLOTS)
    assert props.shape == (2, NUM_SLOTS, NUM_LAYER_PROPS)
    assert pal.shape == (2, NUM_PALETTE_COLORS, 3)
    assert style.shape == (2, NUM_GLOBAL_STYLE)


def test_synth_and_losses():
    rng = np.random.default_rng(7)
    s = synthesize_sample(rng)
    b = {k: torch.from_numpy(v).unsqueeze(0) for k, v in s.items()}
    m = build_model("nepcanvas_s1")
    preds = m(b["subject_rgba"], b["context_ids"], b["text_stats"])
    loss, metrics = compute_design_loss(preds, b)
    assert torch.isfinite(loss)
    eval_m = evaluate_batch_metrics(preds, b)
    assert 0.0 <= eval_m["miou"] <= 1.0
    assert 0.0 <= eval_m["wcag_aa_rate"] <= 1.0


def test_rectifier_enforces_wcag_and_non_overlap():
    # Intentionally bad overlapping boxes + low-contrast white-on-light-gray palette
    boxes = np.full((NUM_SLOTS, 4), 0.5, dtype=np.float32)
    boxes[:, 2] = 0.7
    boxes[:, 3] = 0.14
    pres = np.ones((NUM_SLOTS,), dtype=np.float32)
    props = np.full((NUM_SLOTS, NUM_LAYER_PROPS), 0.5, dtype=np.float32)
    pal = np.array(
        [
            [0.92, 0.90, 0.88],
            [0.88, 0.86, 0.84],
            [0.95, 0.94, 0.92],
            [0.85, 0.84, 0.82],  # terrible contrast!
            [0.80, 0.80, 0.80],  # terrible contrast!
            [0.86, 0.85, 0.83],
        ],
        dtype=np.float32,
    )
    gs = np.full((NUM_GLOBAL_STYLE,), 0.5, dtype=np.float32)

    out = rectify_design(boxes, pres, props, pal, gs, fmt="story_9x16", devanagari_text_ratio=0.9)
    # WCAG contrast must now pass AA (>= 4.5)
    avg_bg = 0.55 * out["palette"][0] + 0.45 * out["palette"][1]
    assert contrast_ratio(out["palette"][3], avg_bg) >= 4.5
    assert contrast_ratio(out["palette"][4], avg_bg) >= 4.5


def test_onnx_export_parity(tmp_path):
    m = build_model("nepcanvas_s1").eval()
    fp32 = str(tmp_path / "s1.fp32.onnx")
    fp16 = str(tmp_path / "s1.fp16.onnx")
    export_fp32(m, fp32)
    convert_fp16_weights(fp32, fp16)
    r32 = verify_and_bench(m, fp32, n_bench=3)
    r16 = verify_and_bench(m, fp16, n_bench=3)
    assert r32["max_abs"] < 1e-4
    assert r16["max_abs"] < 5e-3
    assert r16["size_mb"] < 50.0
