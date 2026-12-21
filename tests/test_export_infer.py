import numpy as np, torch
from nepmatte.export import export_onnx, parity, quantize_int8
from nepmatte.infer import Matter, guided_filter, id_crop, estimate_foreground
from nepmatte.models.nepmatte import PRESETS, NepMatte, NepMatteConfig


def _tiny():
    return NepMatte(NepMatteConfig.from_dict({**PRESETS["nepmatte_s0"].to_dict(), "pretrained": False})).eval()


def test_onnx_parity_and_matter(tmp_path):
    m = _tiny()
    p = str(tmp_path / "m.onnx")
    export_onnx(m, p, (128, 96))
    d = parity(m, p, (128, 96))
    assert d["max_abs"] < 1e-3, d
    mt = Matter(p, threads=1)
    rgb = (np.random.rand(200, 150, 3) * 255).astype(np.uint8)
    a = mt.alpha(rgb)
    assert a.shape == (200, 150) and a.min() >= 0 and a.max() <= 1
    out = mt.composite(rgb, a, "blue")
    assert out.shape == (200, 150, 3) and out.dtype == np.uint8
    assert mt.composite(rgb, a, None).shape == (200, 150, 4)


def test_int8_quantization_runs(tmp_path):
    m = _tiny()
    p = str(tmp_path / "m.onnx")
    export_onnx(m, p, (128, 96))
    arr = [(np.random.rand(1, 3, 128, 96) * 255).astype(np.float32) for _ in range(4)]
    q = quantize_int8(p, str(tmp_path / "q.onnx"), arr)
    import onnxruntime as ort
    out = ort.InferenceSession(q, providers=["CPUExecutionProvider"]).run(None, {"image": arr[0]})[0]
    assert out.shape == (1, 1, 128, 96) and np.isfinite(out).all()


def test_guided_filter_and_idcrop():
    g = np.random.rand(64, 64).astype(np.float32)
    assert guided_filter(g, g, 3, 1e-3).shape == g.shape
    a = np.zeros((200, 100), np.float32); a[40:190, 30:70] = 1
    rgb = np.full((200, 100, 3), 120, np.uint8)
    c = id_crop(rgb, a)
    assert abs(c.shape[1] / c.shape[0] - 0.75) < 0.03


def test_idcrop_lowres_mapping_and_empty_fallback():
    rgb = (np.random.rand(400, 300, 3) * 255).astype(np.uint8)
    a_full = np.zeros((400, 300), np.float32)
    a_full[80:360, 90:210] = 1.0
    a_low = np.zeros((40, 30), np.float32)
    a_low[8:36, 9:21] = 1.0

    c_full = id_crop(rgb, a_full)
    c_low = id_crop(rgb, a_low)
    assert abs(c_low.shape[0] - c_full.shape[0]) <= 2
    assert abs(c_low.shape[1] - c_full.shape[1]) <= 2
    assert abs(c_low.shape[1] / c_low.shape[0] - 0.75) < 0.02

    # Empty mask fallback returns uncropped image for both full-res and low-res alpha
    empty_full = np.zeros((400, 300), np.float32)
    empty_low = np.zeros((40, 30), np.float32)
    assert np.array_equal(id_crop(rgb, empty_full), rgb)
    assert np.array_equal(id_crop(rgb, empty_low), rgb)


def test_refine_alpha_matches_alpha(tmp_path):
    m = _tiny()
    p = str(tmp_path / "m.onnx")
    export_onnx(m, p, (128, 96))
    mt = Matter(p, threads=1)
    rgb = (np.random.rand(200, 150, 3) * 255).astype(np.uint8)
    a1 = mt.alpha(rgb)
    a2 = mt.refine_alpha(rgb, mt.alpha_lowres(rgb))
    assert a1.shape == a2.shape
    assert np.allclose(a1, a2, atol=1e-6)


def test_int8_gate_and_degrade(tmp_path):
    from nepmatte.export import degrade_arrays, int8_gate

    m = _tiny()
    p = str(tmp_path / "m.onnx")
    export_onnx(m, p, (128, 96))
    arr = [(np.random.rand(1, 3, 128, 96) * 255).astype(np.float32) for _ in range(4)]
    deg = degrade_arrays(arr)
    assert len(deg) == 4 and all(d.shape == arr[0].shape and d.dtype == np.float32 and d.min() >= 0 and d.max() <= 255 for d in deg)
    q = quantize_int8(p, str(tmp_path / "q.onnx"), arr + deg, 99.99, "Percentile")
    g = int8_gate(p, q, arr)
    assert set(g) >= {"mean_abs_diff", "p95_abs_diff", "ok"} and np.isfinite(g["mean_abs_diff"])
    assert not int8_gate(p, q, arr, max_mean=-1.0)["ok"]
