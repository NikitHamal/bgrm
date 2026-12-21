import os, sys
import cv2, numpy as np
from nepmatte import train, cli
from nepmatte.export import export_all


def _args(out, synth_dir, *extra):
    return ["train", "--preset", "nepmatte_s0", "--out", out, "--data", synth_dir, "--no-pretrained", "--batch", "8", "--res", "128x96",
            "--hi-frac", "0.0", "--minutes", "5", "--max-steps", "8", "--workers", "0", "--eval-n", "16", "--no-export",
            "--warmup-min", "0.01", *extra]


def test_kd_and_init_paths(synth_dir, tmp_path, monkeypatch):
    t = str(tmp_path / "teacher")
    monkeypatch.setattr(sys, "argv", _args(t, synth_dir)); train.main()
    s = str(tmp_path / "student")
    monkeypatch.setattr(sys, "argv", _args(s, synth_dir, "--teacher", t + "/ema.pt", "--init", t + "/ema.pt", "--kd", "0.5")); train.main()
    assert os.path.exists(s + "/ema.pt")
    # resume: same out dir continues from last.pt
    monkeypatch.setattr(sys, "argv", _args(s, synth_dir, "--max-steps", "12")); train.main()
    from nepmatte.checkpoint import safe_load_checkpoint
    assert safe_load_checkpoint(s + "/last.pt", required_keys=("cfg", "step"), state_dict_keys=("raw", "ema"))["step"] == 12


def test_export_all_and_cli(synth_dir, tmp_path, monkeypatch):
    r = str(tmp_path / "r")
    monkeypatch.setattr(sys, "argv", _args(r, synth_dir)); train.main()
    info = export_all(r + "/ema.pt", str(tmp_path / "onnx"), hw=(128, 96), calib_store=synth_dir + "/val")
    assert info["parity"]["max_abs"] < 1e-3 and "fp32_mb" in info
    onnx_file = [f for f in os.listdir(tmp_path / "onnx") if f.endswith(".fp32.onnx")][0]
    img_dir = tmp_path / "in"; img_dir.mkdir()
    cv2.imwrite(str(img_dir / "a.jpg"), (np.random.rand(240, 180, 3) * 255).astype(np.uint8))
    monkeypatch.setattr(sys, "argv", ["cli", "--model", str(tmp_path / "onnx" / onnx_file), "--input", str(img_dir), "--out", str(tmp_path / "o"),
                                      "--bg", "blue", "--size", "90x120", "--save-alpha"])
    cli.main()
    assert cv2.imread(str(tmp_path / "o" / "a.jpg")).shape == (120, 90, 3)
    assert cv2.imread(str(tmp_path / "o" / "a_alpha.png"), cv2.IMREAD_GRAYSCALE).shape == (120, 90)


def _export_tiny_onnx(tmp_path):
    from nepmatte.export import export_onnx
    from nepmatte.models.nepmatte import PRESETS, NepMatte, NepMatteConfig

    m = NepMatte(NepMatteConfig.from_dict({**PRESETS["nepmatte_s0"].to_dict(), "pretrained": False})).eval()
    p = str(tmp_path / "tiny.onnx")
    export_onnx(m, p, (128, 96))
    return p


def test_cli_id_crop_runs_bounded_postproc_once(tmp_path, monkeypatch):
    from nepmatte import infer

    p = _export_tiny_onnx(tmp_path)
    img_dir = tmp_path / "in"; img_dir.mkdir()
    cv2.imwrite(str(img_dir / "portrait.jpg"), (np.random.rand(1200, 900, 3) * 255).astype(np.uint8))

    # Return a deterministic foreground mask in low-res space so id_crop crops the image
    lowres_calls = []

    def fake_lowres(self, rgb):
        lowres_calls.append(rgb.shape[:2])
        a = np.zeros((128, 96), np.float32)
        a[24:112, 24:72] = 1.0
        return a

    gf_shapes, fg_shapes = [], []
    orig_gf, orig_fg = infer.guided_filter, infer.estimate_foreground

    def spy_gf(guide, src, r, eps):
        gf_shapes.append(guide.shape)
        return orig_gf(guide, src, r, eps)

    def spy_fg(img, alpha, r1=45, r2=6):
        fg_shapes.append(alpha.shape)
        return orig_fg(img, alpha, r1=r1, r2=r2)

    monkeypatch.setattr(infer.Matter, "alpha_lowres", fake_lowres)
    monkeypatch.setattr(infer, "guided_filter", spy_gf)
    monkeypatch.setattr(infer, "estimate_foreground", spy_fg)

    out_dir = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", [
        "cli", "--model", p, "--input", str(img_dir), "--out", str(out_dir),
        "--bg", "blue", "--id-crop", "--size", "100x130", "--save-alpha",
    ])
    cli.main()

    # Pass 1 on native image + Pass 2 on cropped portrait
    assert len(lowres_calls) == 2 and lowres_calls[0] == (1200, 900) and lowres_calls[1] != (1200, 900)
    # Refinement and Blur-Fusion run exactly once, bounded by 2x target size (200x260)
    assert len(gf_shapes) == 1 and len(fg_shapes) == 1
    assert gf_shapes[0][0] <= 260 and gf_shapes[0][1] <= 200
    assert fg_shapes[0] == gf_shapes[0]
    # Final composite and saved alpha match requested --size dimensions
    assert cv2.imread(str(out_dir / "portrait.jpg")).shape == (130, 100, 3)
    assert cv2.imread(str(out_dir / "portrait_alpha.png"), cv2.IMREAD_GRAYSCALE).shape == (130, 100)


def test_cli_max_side_cap_and_disable(tmp_path, monkeypatch):
    p = _export_tiny_onnx(tmp_path)
    img_dir = tmp_path / "in"; img_dir.mkdir()
    cv2.imwrite(str(img_dir / "big.jpg"), (np.random.rand(2000, 1500, 3) * 255).astype(np.uint8))

    out_capped = tmp_path / "out_capped"
    monkeypatch.setattr(sys, "argv", [
        "cli", "--model", p, "--input", str(img_dir), "--out", str(out_capped),
        "--bg", "white", "--save-alpha",
    ])
    cli.main()
    assert cv2.imread(str(out_capped / "big.jpg")).shape == (1600, 1200, 3)
    assert cv2.imread(str(out_capped / "big_alpha.png"), cv2.IMREAD_GRAYSCALE).shape == (1600, 1200)

    out_full = tmp_path / "out_full"
    monkeypatch.setattr(sys, "argv", [
        "cli", "--model", p, "--input", str(img_dir), "--out", str(out_full),
        "--bg", "white", "--max-side", "0", "--no-refine",
    ])
    cli.main()
    assert cv2.imread(str(out_full / "big.jpg")).shape == (2000, 1500, 3)


def test_cli_no_upscale_and_transparent_png(tmp_path, monkeypatch):
    from nepmatte import infer

    p = _export_tiny_onnx(tmp_path)
    img_dir = tmp_path / "in"; img_dir.mkdir()
    cv2.imwrite(str(img_dir / "small.jpg"), (np.random.rand(120, 90, 3) * 255).astype(np.uint8))

    gf_shapes = []
    orig_gf = infer.guided_filter

    def spy_gf(guide, src, r, eps):
        gf_shapes.append(guide.shape)
        return orig_gf(guide, src, r, eps)

    monkeypatch.setattr(infer, "guided_filter", spy_gf)

    out_dir = tmp_path / "out_rgba"
    monkeypatch.setattr(sys, "argv", [
        "cli", "--model", p, "--input", str(img_dir), "--out", str(out_dir),
        "--bg", "transparent", "--size", "200x260", "--save-alpha",
    ])
    cli.main()

    assert gf_shapes == [(120, 90)]
    rgba = cv2.imread(str(out_dir / "small.png"), cv2.IMREAD_UNCHANGED)
    assert rgba.shape == (260, 200, 4)
    assert cv2.imread(str(out_dir / "small_alpha.png"), cv2.IMREAD_GRAYSCALE).shape == (260, 200)
