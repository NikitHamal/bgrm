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
