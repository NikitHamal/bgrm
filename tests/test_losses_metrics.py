import torch
from nepmatte.losses import lap_loss, grad_loss, trimap_from_alpha, matting_loss
from nepmatte.metrics import matting_metrics


def _alpha():
    a = torch.zeros(2, 1, 64, 64)
    a[:, :, 16:48, 16:48] = 1
    a[:, :, 14:16, 16:48] = 0.5
    return a


def test_zero_loss_on_identical():
    a = _alpha()
    assert lap_loss(a, a) == 0 and grad_loss(a, a) == 0


def test_metrics_perfect_and_worst():
    a = _alpha()
    m = matting_metrics(a, a)
    assert m["sad"].max() == 0 and m["iou"].min() == 1
    m2 = matting_metrics(1 - a, a)
    assert m2["mad"].min() > 100


def test_trimap_has_three_classes():
    t = trimap_from_alpha(_alpha(), 1)
    assert set(t.unique().tolist()) == {0, 1, 2}


def test_matting_loss_prefers_correct_prediction():
    a = _alpha()
    logit = lambda p: torch.logit(p.clamp(0.01, 0.99))
    def out(p):
        return {"l1": logit(p), "l2": logit(torch.nn.functional.avg_pool2d(p, 2)), "l4": logit(torch.nn.functional.avg_pool2d(p, 4)),
                "l8": logit(torch.nn.functional.avg_pool2d(p, 8)), "tri8": torch.randn(2, 3, 8, 8)}
    fg, bg = torch.rand(2, 3, 64, 64), torch.rand(2, 3, 64, 64)
    good, _ = matting_loss(out(a), a, fg, bg)
    bad, _ = matting_loss(out(1 - a), a, fg, bg)
    assert good < bad
