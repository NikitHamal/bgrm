import pytest, torch
from nepmatte.models.nepmatte import PRESETS, NepMatte, NepMatteConfig, count_params


@pytest.mark.parametrize("name", ["nepmatte_s0", "nepmatte_s1", "nepmatte_l0", "nepmatte_v2_s1", "nepmatte_v2_pro"])
def test_forward_shapes_and_grad(name):
    cfg = NepMatteConfig.from_dict({**PRESETS[name].to_dict(), "pretrained": False})
    m = NepMatte(cfg).train()
    x = torch.rand(2, 3, 128, 96) * 255
    out = m(x, aux=True)
    assert out["l1"].shape == (2, 1, 128, 96)
    assert out["l2"].shape == (2, 1, 64, 48) and out["l4"].shape == (2, 1, 32, 24) and out["l8"].shape == (2, 1, 16, 12)
    assert out["tri8"].shape == (2, 3, 16, 12)
    a = m(x)
    assert a.min() >= 0 and a.max() <= 1
    a.mean().backward()
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)


def test_param_budget_small_models():
    for name, limit in (("nepmatte_s0", 3.0), ("nepmatte_s1", 6.5), ("nepmatte_v2_s1", 6.5)):
        cfg = NepMatteConfig.from_dict({**PRESETS[name].to_dict(), "pretrained": False})
        assert count_params(NepMatte(cfg)) < limit, name


@pytest.mark.parametrize("name", ["nepmatte_s0", "nepmatte_v2_s1"])
def test_refinement_heads_start_as_identity(name):
    cfg = NepMatteConfig.from_dict({**PRESETS[name].to_dict(), "pretrained": False})
    m = NepMatte(cfg).eval()
    o = m(torch.rand(1, 3, 64, 64) * 255, aux=True)
    up = o["l8"]
    for _ in range(3):
        up = torch.nn.functional.interpolate(up, scale_factor=2, mode="bilinear", align_corners=False)
    assert torch.allclose(o["l1"], up, atol=1e-5)
