#!/usr/bin/env python3
"""Download/warm every pretrained encoder used by the presets (fails early instead of 20 min into a session)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import timm  # noqa: E402

from nepmatte.models.nepmatte import PRESETS  # noqa: E402

for enc in sorted({c.encoder for c in PRESETS.values()}):
    m = timm.create_model(enc, pretrained=True, features_only=True)
    n = sum(p.numel() for p in m.parameters()) / 1e6
    print(f"ok {enc}: {n:.2f}M params, strides {list(m.feature_info.reduction())}")
