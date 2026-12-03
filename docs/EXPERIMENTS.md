# Experiments log (what was actually run, with numbers)

All runs on the MoLab CPU prep box (20 vCPU, 160 GB RAM, no GPU), 2025-12 session. Nothing here is a final result.

## E1 - architecture latency/size (random weights; speed only)
`python -m nepmatte.bench` -> `docs/results/bench_presets.json`. ONNX Runtime CPU, fp32, static shapes, median of 15.

| preset | encoder | input HxW | params M | GMACs | ONNX MB | ms 1T | ms 2T | ms 4T |
|---|---|---|---|---|---|---|---|---|
| s0 | mobilenetv3_small_100 | 416x320 | 0.99 | 0.26 | 3.8 | 14.6 | 13.5 | 10.4 |
| s1 | mobilenetv4_conv_small | 512x384 | 1.42 | 1.01 | 5.4 | 23.8 | 14.2 | 14.0 |
| s2 | mobilenetv4_conv_medium | 512x384 | 7.43 | 3.61 | 28.1 | 55.7 | 40.2 | 25.3 |
| l0 | mobilenetv4_conv_medium (wide dec.) | 640x480 | 7.54 | 8.66 | 28.6 | 178 | 99.7 | 57.8 |
| l1 | mobilenetv4_conv_large (wide dec.) | 768x576 | 30.5 | 24.6 | 115.9 | 388 | 214 | 120 |

Caveat: server-class x86 cores under gVisor. Phones and old laptops will be several times slower; measure on target devices.

## E2 - real-data smoke training (pipeline validation, NOT a quality result)
Stores: 33,900 train / 525 val (AISegment, split by session group, Kaggle duplicate tree removed) / 24 OOD real photos (hairfaces + maadaa samples).
`nepmatte_s1`, ImageNet-pretrained MobileNetV4-small encoder, 256x192, batch 32, **14 minutes, ~330 steps (~10k images, 0.3 epoch)**, CPU only,
heavily contended by a concurrent archive job (10-14 img/s).

Loss fell 0.607 -> 0.275 (steps 50 -> 300). Final EMA metrics evaluated at 256x192 (MAD/MSE x1e3, SAD/Grad /1e3):

| set | MAD | MSE | SAD | Grad | unknown-band MAD | IoU |
|---|---|---|---|---|---|---|
| val composites (held-out bg) | 17.3 | 11.0 | 0.85 | 0.36 | 48.1 | 0.968 |
| val real photos | 15.5 | 9.6 | 0.76 | 0.32 | 44.4 | 0.971 |
| OOD real photos (24) | 23.2 | 14.3 | 1.14 | 0.46 | 64.0 | 0.952 |

Qualitative: `docs/results/samples_s1_cpu14min.jpg` (cols: input | GT | pred | pred on ID-blue; first 4 rows val composites,
last 4 rows OOD selfies). Subject localisation is already right, including phone selfies; **hair strands/edges are still coarse and a few
background blobs remain** - expected after 0.3 epoch; the GPU session trains ~3-4 orders of magnitude more samples. EMA(0.9995) with so few
steps also lags the raw weights, so these numbers understate the trained state.
What E2 does establish: data stores, GPU-side augmentation (run on CPU here), losses, EMA, eval, checkpoint/resume, KD/init paths all work on real data.

## E3 - tests
`pytest`: 18 tests pass on the MoLab box (model shapes/grad/identity-init, losses/metrics, store/compositor/foreground estimation,
ONNX parity < 1e-3, int8 QDQ runs, guided filter/ID crop, train smoke incl. hi-res stage, KD + init + resume, export_all + CLI).

## E4 - GPU session: CPU stress suite on phase-1 EMA (difficult photos), 14 conditions x 24 held-out subjects
`scripts/hard_eval.py` re-photographs held-out subjects under hard conditions (MAD x1e3, lower is better; run niced on the box CPU, never on the GPU).
Phase 1 (p1) weak spots, identical across all sizes: **tilted 28 deg (~22-24), messaging-app low-res (S1/S2 ~22, S0 78, L1 65), dark-on-dark wall (S0 34, S1/S2 11, L1 18),
motion blur (~12-15), low light + noise (7-15), far subject (S0 12), edge-cropped (S0 11)**. Clean/camouflage/white-on-white/backlit/warm are all 1.4-3.
Reaction: phase 2 launched with wider rotation (+-26 deg), scale (up to 1.75), and low-contrast / motion / low-light / low-res augmentation (`gpu_aug.py`).
Early phase-2 read (45 min in, peak LR, EMA still noisy): tilted 22 -> 3-10, far-subject S0 12 -> 3, L1 low-res 65 -> 30, L1 motion 15 -> 7; clean-condition MAD
temporarily up for S1 (high LR) - to be re-measured on the final EMA.

## E5 - shipped-artefact audit (fp32 vs fp16 vs int8 through ONNX Runtime CPU on the same hard suite)
| case set (mean MAD x1e3) | S1 fp32 | S1 fp16 | S1 int8 | S0 fp32 | S0 int8 |
|---|---|---|---|---|---|
| 14 hard conditions | 7.02 | 7.02 | 7.26 | 12.4 | **33.9** |

fp16 is lossless; S1 int8 is fine; **S0 int8 collapses on hard inputs (camouflage 2.8 -> 26, edge-cropped 6 -> 91, low-res 67 -> 113)** even though it looks acceptable on
clean photos. Fix: `export.py` now (a) calibrates on clean + degraded inputs, (b) tries Percentile 99.999 / 99.99 / MinMax, and (c) **gates** each int8 file against fp32 on clean +
degraded inputs (mean |diff| <= 2, p95 <= 6 on the 0..255 alpha scale), deleting and flagging (`int8_rejected`) any file that fails. On the p1 S0 weights all three
trials failed (mean diff 7.1 / 7.1 / 15.5) so S0 ships fp16 (1.9 MB) - already tiny. Tests: `test_int8_gate_and_degrade`.

## Not yet run
Ablations in docs/DESIGN.md, comparison against MODNet/RVM/P3M-Net/BiRefNet on the same suite, real-device latency, the web/Android apps on hardware, a consented Nepali school-photo test set.
