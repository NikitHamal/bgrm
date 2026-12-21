"""Regression tests for safe weights_only=True checkpoint loading and structure validation."""
from __future__ import annotations

import pickle

import pytest
import torch

from nepcanvas.export import export_checkpoint
from nepcanvas.model import build_model as build_nepcanvas_model
from nepmatte.checkpoint import safe_load_checkpoint
from nepmatte.models import PRESETS, NepMatte, NepMatteConfig, load_checkpoint
from scripts.ship import ema_step

_EXECUTED: list[str] = []


def _record_execution(tag: str) -> str:
    _EXECUTED.append(tag)
    return tag


class _ExploitGadget:
    """Benign custom pickled class whose __reduce__ records if unpickling executes it."""

    def __init__(self, tag: str = "pwned"):
        self.tag = tag

    def __reduce__(self):
        return (_record_execution, (self.tag,))


def test_valid_nepmatte_ema_and_last_checkpoints_load_safely(tmp_path):
    cfg = NepMatteConfig.from_dict({**PRESETS["nepmatte_s0"].to_dict(), "pretrained": False})
    model = NepMatte(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

    ema_path = tmp_path / "ema.pt"
    torch.save({"cfg": cfg.to_dict(), "model": model.state_dict(), "step": 42}, ema_path)

    loaded_model, sd, loaded_cfg = load_checkpoint(str(ema_path), map_location="cpu", build_model=True)
    assert loaded_model is not None
    assert loaded_cfg.name == cfg.name
    assert set(sd.keys()) == set(model.state_dict().keys())
    assert ema_step(str(tmp_path)) == 42

    last_path = tmp_path / "last.pt"
    torch.save(
        {
            "cfg": cfg.to_dict(),
            "raw": model.state_dict(),
            "ema": model.state_dict(),
            "opt": opt.state_dict(),
            "step": 42,
            "elapsed": 12.5,
        },
        last_path,
    )
    loaded_last = safe_load_checkpoint(
        str(last_path),
        map_location="cpu",
        required_keys=("cfg", "opt", "step", "elapsed"),
        state_dict_keys=("raw", "ema"),
    )
    assert loaded_last["step"] == 42
    assert loaded_last["elapsed"] == 12.5
    _, sd_from_last, _ = load_checkpoint(str(last_path), map_location="cpu", build_model=False)
    assert set(sd_from_last.keys()) == set(model.state_dict().keys())


def test_valid_nepcanvas_checkpoint_loads_and_exports_safely(tmp_path):
    model = build_nepcanvas_model("nepcanvas_s1").eval()
    ckpt_path = tmp_path / "best.pt"
    torch.save(
        {
            "preset": "nepcanvas_s1",
            "epoch": 1,
            "step": 10,
            "model": model.state_dict(),
            "ema": model.state_dict(),
            "metrics": {"loss": 0.5, "miou": 0.75},
        },
        ckpt_path,
    )

    loaded = safe_load_checkpoint(
        str(ckpt_path),
        map_location="cpu",
        required_keys=("preset",),
        any_state_dict_keys=("ema", "model"),
    )
    assert loaded["preset"] == "nepcanvas_s1"

    out_dir = tmp_path / "exported"
    report = export_checkpoint(str(ckpt_path), str(out_dir), name_prefix="safe_s1")
    assert report["preset"] == "nepcanvas_s1"
    assert (out_dir / "safe_s1.fp32.onnx").exists()


def test_unsafe_pickled_callable_rejected_without_execution(tmp_path):
    _EXECUTED.clear()
    bad_ckpt = tmp_path / "ema.pt"
    torch.save(
        {
            "cfg": PRESETS["nepmatte_s0"].to_dict(),
            "preset": "nepcanvas_s1",
            "step": 1,
            "model": {"w": torch.zeros(1)},
            "payload": _ExploitGadget("should_never_run"),
        },
        bad_ckpt,
    )

    with pytest.raises((pickle.UnpicklingError, RuntimeError)):
        safe_load_checkpoint(str(bad_ckpt))
    assert _EXECUTED == []

    with pytest.raises((pickle.UnpicklingError, RuntimeError)):
        load_checkpoint(str(bad_ckpt), build_model=False)
    assert _EXECUTED == []

    with pytest.raises((pickle.UnpicklingError, RuntimeError)):
        export_checkpoint(str(bad_ckpt), str(tmp_path / "out"))
    assert _EXECUTED == []

    assert ema_step(str(tmp_path)) is None
    assert _EXECUTED == []


def test_checkpoint_structure_validation(tmp_path):
    # Non-mapping root object
    list_ckpt = tmp_path / "list.pt"
    torch.save([1, 2, 3], list_ckpt)
    with pytest.raises(ValueError, match="mapping"):
        safe_load_checkpoint(str(list_ckpt))

    # Missing required key 'cfg'
    no_cfg = tmp_path / "no_cfg.pt"
    torch.save({"model": {"w": torch.zeros(1)}}, no_cfg)
    with pytest.raises(KeyError, match="cfg"):
        load_checkpoint(str(no_cfg))

    # Non-mapping 'cfg'
    bad_cfg = tmp_path / "bad_cfg.pt"
    torch.save({"cfg": "not-a-dict", "model": {"w": torch.zeros(1)}}, bad_cfg)
    with pytest.raises(ValueError, match="cfg"):
        load_checkpoint(str(bad_cfg))

    # Missing required key 'preset'
    no_preset = tmp_path / "no_preset.pt"
    torch.save({"model": {"w": torch.zeros(1)}}, no_preset)
    with pytest.raises(KeyError, match="preset"):
        export_checkpoint(str(no_preset), str(tmp_path / "out"))

    # Non-tensor values inside state_dict
    bad_sd = tmp_path / "bad_sd.pt"
    torch.save({"cfg": PRESETS["nepmatte_s0"].to_dict(), "model": {"w": [1, 2, 3]}}, bad_sd)
    with pytest.raises(ValueError, match="torch.Tensor"):
        load_checkpoint(str(bad_sd))

    # Empty state_dict
    empty_sd = tmp_path / "empty_sd.pt"
    torch.save({"cfg": PRESETS["nepmatte_s0"].to_dict(), "model": {}}, empty_sd)
    with pytest.raises(ValueError, match="non-empty"):
        load_checkpoint(str(empty_sd))
