import numpy as np, torch
from nepmatte.data.gpu_aug import AugConfig, GPUCompositor, estimate_foreground
from nepmatte.data.store import RGBAStore, batch_loader, load_bank


def test_store_roundtrip_and_loader(synth_dir):
    st = RGBAStore(synth_dir + "/train")
    assert st.arr.shape[-1] == 4 and st.n == 48
    it = iter(batch_loader(synth_dir + "/train", 8, workers=0))
    x, idx = next(it)
    assert x.shape == (8, 128, 96, 4) and x.dtype == torch.uint8


def test_compositor_train_and_eval(synth_dir):
    bank = load_bank(synth_dir + "/bg_train.npy", torch.device("cpu"))
    st = RGBAStore(synth_dir + "/train")
    rgba = torch.from_numpy(st.gather(np.arange(8)))
    comp = GPUCompositor(bank, (128, 96), AugConfig(p_distract=1.0), seed=0)
    d = comp(rgba, train=True)
    assert d["img"].shape == (8, 3, 128, 96) and d["alpha"].shape == (8, 1, 128, 96)
    for k in d:
        assert torch.isfinite(d[k]).all() and d[k].min() >= 0 and d[k].max() <= 1.0001
    e1 = GPUCompositor(bank, (128, 96), seed=5)(rgba, train=False)
    e2 = GPUCompositor(bank, (128, 96), seed=5)(rgba, train=False)
    assert torch.equal(e1["img"], e2["img"])  # deterministic eval
    # eval-mode alpha is the stored alpha (identity warp)
    assert (e1["alpha"] - rgba[..., 3:].permute(0, 3, 1, 2).float() / 255).abs().mean() < 0.02


def test_foreground_estimation_removes_background_bleed():
    h = w = 64
    a = torch.zeros(1, 1, h, w); a[..., :, 32:] = 1.0
    a[..., :, 30:32] = 0.5
    fg = torch.full((1, 3, h, w), 0.8); bg = torch.full((1, 3, h, w), 0.1)
    img = a * fg + (1 - a) * bg
    est = estimate_foreground(img, a, r1=9, r2=3)
    assert (est[..., 40:60] - 0.8).abs().max() < 0.05
    assert (est[..., 31] - 0.8).abs().mean() < 0.1  # semi-transparent pixel recovers fg colour
