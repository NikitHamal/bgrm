import json, os, sys
from nepmatte import train


def test_train_smoke_cpu(synth_dir, tmp_path, monkeypatch):
    out = str(tmp_path / "run")
    monkeypatch.setattr(sys, "argv", ["train", "--preset", "nepmatte_s0", "--out", out, "--data", synth_dir, "--no-pretrained",
        "--batch", "8", "--res", "128x96", "--hi-res", "192x144", "--hi-frac", "0.5", "--minutes", "5", "--max-steps", "12",
        "--workers", "0", "--eval-n", "16", "--no-export", "--warmup-min", "0.01"])
    train.main()
    assert os.path.exists(out + "/ema.pt") and os.path.exists(out + "/final_metrics.json")
    m = json.load(open(out + "/final_metrics.json"))["metrics"]
    assert "val_comp/mad" in m and "ood_real/sad" in m
