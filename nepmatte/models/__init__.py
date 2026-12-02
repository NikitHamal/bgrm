from .nepmatte import PRESETS, NepMatte, NepMatteConfig, build, count_params  # noqa: F401

import torch


def load_checkpoint(path: str, map_location="cpu", build_model: bool = False):
    """Returns (model_or_None, state_dict, cfg). Accepts ema.pt / last.pt / exported-style checkpoints."""
    ck = torch.load(path, map_location=map_location, weights_only=False)
    cfg = NepMatteConfig.from_dict(ck["cfg"])
    sd = ck.get("model", ck.get("ema"))
    model = None
    if build_model:
        model = NepMatte(NepMatteConfig.from_dict({**cfg.to_dict(), "pretrained": False}))
        model.load_state_dict(sd)
    return model, sd, cfg
