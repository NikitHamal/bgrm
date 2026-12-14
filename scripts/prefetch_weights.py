import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import timm
from nepmatte.models import PRESETS

seen = set()
for cfg in PRESETS.values():
    enc = cfg.encoder
    if enc in seen:
        continue
    seen.add(enc)
    if enc.startswith("dinov2_dual:"):
        _, dino_name, cnn_name = enc.split(":", 2)
        m1 = timm.create_model(dino_name, pretrained=True, dynamic_img_size=True)
        m2 = timm.create_model(cnn_name, pretrained=True, features_only=True)
        print(f"ok {dino_name} + {cnn_name}", flush=True)
    else:
        m = timm.create_model(enc, pretrained=True, features_only=True)
        print(f"ok {enc}: {sum(p.numel() for p in m.parameters())/1e6:.2f}M params, strides {list(m.feature_info.reduction())}", flush=True)
