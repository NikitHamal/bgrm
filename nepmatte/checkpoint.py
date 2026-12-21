"""Safe PyTorch checkpoint loading helpers (always enforces weights_only=True)."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Dict

import torch


def _validate_state_dict(sd: Any, key_name: str, path: Any) -> Dict[str, torch.Tensor]:
    if not isinstance(sd, Mapping) or not sd:
        raise ValueError(f"Checkpoint {path!r} key {key_name!r} must be a non-empty state_dict mapping")
    for k, v in sd.items():
        if not isinstance(k, str) or not isinstance(v, torch.Tensor):
            raise ValueError(
                f"Checkpoint {path!r} state_dict {key_name!r} must map str keys to torch.Tensor values "
                f"(got key={type(k).__name__}, val={type(v).__name__})"
            )
    return dict(sd)


def safe_load_checkpoint(
    path: Any,
    *,
    map_location: Any = "cpu",
    required_keys: Sequence[str] = (),
    state_dict_keys: Sequence[str] = (),
    any_state_dict_keys: Sequence[str] = (),
) -> Dict[str, Any]:
    """Load a PyTorch checkpoint with weights_only=True and validate its structure.

    Never falls back to weights_only=False.
    """
    ck = torch.load(path, map_location=map_location, weights_only=True)
    if not isinstance(ck, Mapping):
        raise ValueError(f"Checkpoint {path!r} must deserialize to a mapping, got {type(ck).__name__}")
    for key in required_keys:
        if key not in ck:
            raise KeyError(f"Checkpoint {path!r} is missing required key {key!r}")
    for key in state_dict_keys:
        if key not in ck:
            raise KeyError(f"Checkpoint {path!r} is missing required state_dict key {key!r}")
        _validate_state_dict(ck[key], key, path)
    if any_state_dict_keys:
        present = [k for k in any_state_dict_keys if k in ck and ck[k] is not None]
        if not present:
            raise KeyError(
                f"Checkpoint {path!r} must contain at least one state_dict key from {tuple(any_state_dict_keys)!r}"
            )
        for key in present:
            _validate_state_dict(ck[key], key, path)
    return dict(ck)
