# NepCanvas — Sub-50 MB Editable Nepali Poster & Thumbnail Engine

NepCanvas is a compact, client-side graphic layout and color-harmony transformer built alongside **NepMatte** inside `NikitHamal/bgrm`. It takes a foreground subject cutout (optionally produced locally in-browser by NepMatte), occasion/aspect/copy metadata, and an aesthetic preset — and predicts an **editable multi-layer graphic composition** (bounding boxes, presence logits, typography/surface properties, 6-color WCAG-checked palette, and motif/backdrop styling) in a single ~3.5–10.6 ms ONNX forward pass.

Live Design Studio: [`https://nikithamal.github.io/bgrm/design.html`](https://nikithamal.github.io/bgrm/design.html)

---

## Aesthetic Direction

NepCanvas is trained and styled around three modern design grammars tailored for Nepali social, festival, and editorial graphics:

1. **Google Material 3 Expressive** — bold expressive display typography, tonal surface layering, pill/squircle/scalloped containers, and vibrant dynamic color harmonies.
2. **Anthropic Editorial Warmth** — clean editorial restraint, warm linen/stone/terracotta/charcoal palettes, serif/sans contrast, hairline frames, and generous negative space.
3. **Nepali Festive Luxury & Social** — Dashain, Tihar, Holi, New Year (BS), Teej, Wedding, YouTube Thumbnail, and Sale/Promo compositions with Devanagari-aware typographic hierarchy and traditional motif accents.

All predicted layouts pass through a deterministic **grid / overlap / WCAG AA contrast rectifier** (`nepcanvas/rectifier.py` and mirrored in `design.js`) so headlines and captions remain legible and collision-free while every layer stays drag-editable and exportable as crisp **PNG** or **editable SVG**.

---

## Architecture & Training Recipe (v3)

- **Model (`nepcanvas/model.py`):** Compact multi-modal layout & palette transformer (`NepCanvasNet`) conditioning on subject geometry/saliency/color features, occasion/mood/aspect/script embeddings, and deterministic variation seed; outputs per-layer boxes, presence logits, typographic/surface properties, and a 6-color RGB palette.
- **Training Data (`scripts/build_nepcanvas_data.py`, `nepcanvas/data.py`):** 120,000 train + 6,000 validation compositions across 16 shards covering all occasions, aspect ratios (`1:1`, `4:5`, `9:16`, `16:9`, `1.91:1`), Devanagari + English text lengths, and deterministic variation-indexed palettes.
- **Losses (`nepcanvas/losses.py`):** GIoU + L1 box loss, BCE presence loss, Smooth-L1 property & palette loss, differentiable text-overlap penalty, and differentiable WCAG AA contrast loss.
- **Hardware & Distillation (`nepcanvas/train.py`):** Trained in `bf16` on an NVIDIA RTX PRO 6000 Blackwell (96 GB VRAM):
  1. **Teacher (`nepcanvas_teacher`, 118.24M params):** 25 epochs, `batch_size=512`, `lr=2.5e-4`, AdamW `betas=(0.9, 0.95)`, grad clip `1.0`.
  2. **Students (`nepcanvas_s1`, `nepcanvas_l1`):** 30 epochs distilled from the frozen 118M teacher (`kd_weight=0.45`).

---

## v3 Benchmarks & Exported ONNX Artifacts

| Model | Params | Best Epoch | Val Loss | Layout mIoU | Layer Presence Acc | Palette MAE (0–255) | WCAG AA Rate | Text Overlap | FP16 Size | INT8 Size | 1-Thread CPU p50 (FP16) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `nepcanvas_teacher` | 118.24M | 16 / 25 | 0.8495 | 0.7291 | 98.37% | 35.80 | 100.0% | 0.00014 | — | — | — |
| **`nepcanvas_s1`** (Recommended) | **7.02M** | **20 / 30** | **0.8486** | **0.7294** | **98.37%** | **35.55** | **100.0%** | **0.00014** | **13.51 MiB** | **7.65 MiB** | **3.52 ms** |
| **`nepcanvas_l1`** | **20.46M** | **11 / 30** | 1.1261 | 0.7286 | 98.37% | 65.80 | 100.0% | 0.00014 | **39.16 MiB** | **21.30 MiB** | **10.63 ms** |

### Browser-Ready Weights in `models/`
- `models/nepcanvas_s1.fp16.onnx` (`13.51 MiB`, `max_abs = 2.84e-4` vs FP32)
- `models/nepcanvas_l1.fp16.onnx` (`39.16 MiB`, `max_abs = 9.30e-5` vs FP32)

### Private ModelScope Archive (`nikithamal/nepcanvas-private`)
- `onnx_v3/` — FP32, FP16, INT8 ONNX exports and `*.export.json` reports for `nepcanvas_s1` and `nepcanvas_l1`
- `checkpoints/nepcanvas_teacher/`, `checkpoints/nepcanvas_s1/`, `checkpoints/nepcanvas_l1/` — PyTorch checkpoints and `metrics.json`
- `datasets/v3/val_00.npz` — validation shard

---

## Local Usage & Tests

```bash
# Run unit tests (schema, model forward, losses, rectifier, ONNX export)
python3 -m pytest -q tests/test_nepcanvas.py

# Export a trained checkpoint to FP32 / FP16 / INT8 ONNX
python3 -m nepcanvas.export /path/to/best.pt --out ./exports --prefix nepcanvas_s1
```
