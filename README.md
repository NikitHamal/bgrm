# NepMatte (bgrm) - on-device background removal for Nepali student ID photos

Schools in Nepal cut out the background of student photos (taken at school, at home, anywhere) for ID cards. Today that is
manual and slow. NepMatte is a purpose-built, **tiny, trimap-free portrait-matting network family** that runs fully
on-device: low-end Android (Kotlin/Compose), desktop, browser (WASM/WebGPU), and anything else that runs ONNX.

| family | presets | target | params | GMACs | input | notes |
|---|---|---|---|---|---|---|
| **S** (phones) | `nepmatte_s0` / `s1` / `s2` | ultra-low-end / default / flagship Android, tablets, low-end browsers | 1.0 / 1.4 / 7.4 M | 0.26 / 1.0 / 3.6 | 416x320 / 512x384 / 512x384 | int8/fp16/fp32 ONNX, 4-8 MB (S0/S1) |
| **L** (desktop) | `nepmatte_l0` / `l1` | PCs/laptops incl. CPU-only mid-range, desktop browsers | 7.5 / 30.5 M | 8.7 / 24.6 | 640x480 / 768x576 | trained at higher res, distils the S family |

Measured so far (random weights, ONNX Runtime CPU, server-class x86 core - speed only, **not accuracy**; see `docs/results/bench_presets.json`):

| preset | ms @1 thread | ms @4 threads | ONNX MB (fp32) |
|---|---|---|---|
| s0 | 14.6 | 10.4 | 3.8 |
| s1 | 23.8 | 14.0 | 5.4 |
| s2 | 55.7 | 25.3 | 28.1 |
| l0 | 178 | 58 | 28.6 |
| l1 | 388 | 120 | 115.9 |

**Live demo (in-browser, M3 design, Poppins):** https://nikithamal.github.io/bgrm/ · **NepCanvas Design Studio:** https://nikithamal.github.io/bgrm/design.html · **Live training dashboard:** https://nikithamal.github.io/bgrm/live.html

## NepCanvas — sub-50 MB Nepali poster & thumbnail engine

Alongside NepMatte, this repo includes **NepCanvas** (`nepcanvas/` + `design.html`), a sub-50 MB on-device graphic design engine for modern Nepali festival/social posters and thumbnails:

- **Coupled architecture (`nepcanvas/model.py`):** Jointly encodes a 128×128 subject RGBA cutout (from NepMatte), Nepali occasion (12 presets: Dashain, Tihar, Holi, Teej, New Year, Lhosar, Buddha Jayanti, Sale/Offer, Event/Concert, YouTube Thumbnail, School Notice, Editorial Quote), format (4:5, 1:1, 9:16, 16:9), aesthetic mood (including **Material 3 Expressive** and **Anthropic Editorial Warmth**), and Devanagari/English copy statistics.
- **Teacher-student distillation:** Trained via a 118M-parameter teacher on RTX PRO 6000 Blackwell and distilled into browser-ready **NepCanvas S1** (~13 MB FP16) and **NepCanvas L1** (~38 MB FP16) ONNX models.
- **Deterministic aesthetic rectifier (`nepcanvas/rectifier.py`):** Enforces 12-column grid alignment, Devanagari matra/shirorekha vertical headroom, text non-overlap, and WCAG AA/AAA contrast guarantees.
- **Browser studio (`design.html`):** Runs 100% locally via ONNX Runtime Web (WebGPU/WASM) with built-in NepMatte v5 S1 portrait cutout, interactive canvas dragging, live palette tweaking, and PNG + editable SVG export.

## Honest status

* Architecture, data pipeline, losses, trainer, export (fp32/fp16/int8), inference library, CLI, web demo, Android reference app,
  GPU-session orchestrator: **written, unit-tested (pytest), smoke-trained end to end on CPU**.
* **No accuracy claim yet.** "State of the art / history-breaking" is a hypothesis to be confirmed by the GPU session's
  `RESULTS.md` against public baselines (MODNet, RVM, P3M-Net, BiRefNet, RMBG) on held-out + OOD data and, crucially, on a
  consented Nepali school-photo test set (`docs/DATA.md`: none exists in this repo yet - it must be collected).
* Web demo and Android app are source-complete but were not executed in a browser/device here.

Smoke training on real data (14 CPU-minutes, 0.3 epoch, S1 @256x192): held-out IoU 0.97, OOD-photo IoU 0.95, hair edges still coarse -
see `docs/EXPERIMENTS.md` and `docs/results/samples_s1_cpu14min.jpg`. This validates the pipeline, not the final quality.

## Quick start

```bash
pip install -r requirements.txt
python -m pytest -q                                   # model, losses, aug, export parity, int8, train smoke
python -m nepmatte.bench --presets nepmatte_s1 --threads 1 4
python -m nepmatte.cli --model nepmatte_s1_512x384.fp16.onnx --input photos/ --out out/ --bg blue --id-crop --size 413x531
```

## Layout

```
nepmatte/         models/nepmatte.py (architecture+presets) losses.py metrics.py train.py export.py infer.py cli.py bench.py
                  data/{store,gpu_aug,synth}.py
scripts/          prepare_data.py prepare_backgrounds.py verify_data.py stage_gpu_box.sh preflight.py run_session.py
                  collect_results.py prefetch_weights.py molab_exec.py (drive the CPU prep box)
apps/             web/ (ORT-Web) android/ (Kotlin Compose + ORT Mobile)   desktop = nepmatte.cli
docs/             RESEARCH.md DESIGN.md DATA.md GPU_RUNBOOK.md BENCHMARKING.md EXPERIMENTS.md results/
tests/
```

## The GPU session in one line

```bash
bash scripts/stage_gpu_box.sh && python scripts/run_session.py --total-min 710 --elapsed-min 15   # see docs/GPU_RUNBOOK.md
```
