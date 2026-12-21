from collections.abc import Mapping

from .nepmatte import PRESETS, NepMatte, NepMatteConfig, build, count_params  # noqa: F401
from ..checkpoint import safe_load_checkpoint  # noqa: F401


def load_checkpoint(path: str, map_location="cpu", build_model: bool = False):
    """Returns (model_or_None, state_dict, cfg). Accepts ema.pt / last.pt / exported-style checkpoints."""
    ck = safe_load_checkpoint(
        path,
        map_location=map_location,
        required_keys=("cfg",),
        any_state_dict_keys=("model", "ema"),
    )
    if not isinstance(ck["cfg"], Mapping):
        raise ValueError(f"Checkpoint {path!r} key 'cfg' must be a mapping, got {type(ck['cfg']).__name__}")
    cfg = NepMatteConfig.from_dict(ck["cfg"])
    sd = ck["model"] if ck.get("model") is not None else ck["ema"]
    model = None
    if build_model:
        model = NepMatte(NepMatteConfig.from_dict({**cfg.to_dict(), "pretrained": False}))
        model.load_state_dict(sd)
    return model, sd, cfg
