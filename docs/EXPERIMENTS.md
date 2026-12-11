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

## E6 - CUDA MPS trial (negative result)
Five trainers share one GPU at ~290 W of 600 W while reporting 100 % util (mobile-style nets are memory-bandwidth/latency bound). We stopped all trainers with
SIGTERM (exact checkpoint), started a **local** MPS daemon (unix socket only, no network service) and resumed (`scripts/resume_mps.sh`). Per-trainer img/s
was unchanged (L1 46.6 -> 47.4, S1 48.5 -> 50.9, S0 53.8 -> 57.9, S2 43.9 -> 41.8, L0 34.3 -> 29.0): the limiter is not time-slicing. Cost: ~8 min of GPU. Not repeated.
Lesson recorded: a stopped trainer leaves a *zombie* under the marimo PID 1 (nobody reaps), so liveness checks must read `/proc/<pid>/stat` state, not `kill -0`.

## E7 - hard-case suite at phase-2 minute 97 (EMA, 24 held-out subjects x 14 conditions, CPU)
| condition (MAD x1e3, lower=better) | S0 | S1 | S2 | L0 | L1 |
|---|---|---|---|---|---|
| clean_flat | 1.9 | 1.7 | 1.4 | 2.5 | 2.5 |
| camouflage | 3.7 | 2.8 | 2.3 | 4.3 | 2.7 |
| white_on_white | 3.1 | 2.7 | 2.0 | 4.6 | 2.8 |
| dark_on_dark | 43.6 | 13.5 | 11.4 | 38.6 | 17.6 |
| busy_texture | 4.5 | 4.6 | 3.3 | 4.5 | 3.7 |
| person_behind | 4.5 | 3.6 | 2.9 | 5.8 | 3.6 |
| backlit | 2.9 | 2.3 | 1.7 | 2.9 | 2.5 |
| low_light_noise | 12.2 | 7.1 | 7.5 | 15.4 | 9.6 |
| motion_blur | 14.3 | 12.8 | 8.2 | 13.3 | 6.3 |
| messaging_lowres | 60.6 | 18.1 | 19.3 | 44.3 | 31.2 |
| warm_cast | 2.1 | 2.0 | 1.7 | 2.6 | 2.6 |
| far_subject | 2.8 | 1.8 | 1.6 | 2.0 | 4.5 |
| edge_cropped | 5.7 | 8.6 | 2.2 | 28.2 | 4.3 |
| tilted_28deg | 4.6 | 4.7 | 3.8 | 7.0 | 2.9 |
| MEAN | 11.91 | 6.16 | 4.94 | 12.56 | 6.91 |

Mean MAD over the 14 conditions: S0 11.9, S1 6.2, S2 4.9, L0 12.6, L1 6.9 (phase-1 baseline: S0 14.7, S1 7.5, S2 6.7, L1 10.9).
Open weak spots: **dark subject on dark wall** (S0/L0 38-44), **messaging-app low-res** (S0 61, L0 44, L1 31, S1/S2 18-19), motion blur (6-14), L0 edge-cropped (28).
These are the high-LR middle of phase 2 (cosine to ~0 over the remaining 3 h); re-measured at the end on the final EMA and on the shipped ONNX artefacts.

## Not yet run
Ablations in docs/DESIGN.md, comparison against MODNet/RVM/P3M-Net/BiRefNet on the same suite, real-device latency, the web/Android apps on hardware, a consented Nepali school-photo test set.

## E8 - phase-3 hard-case polish with a quality gate (planned at phase-2 minute ~170, executes after phase 2)
Open weak spots from E7 (dark-on-dark, messaging low-res, motion blur) can only be fixed by changing the training distribution, and the five
phase-2 trainers saturate the 96 GB. So after they finish, `scripts/polish_p3.py` (detached, outbound-free) fine-tunes S0/S1/S2/L0 for ~10 min from the final EMA
(lr 2e-4 cosine, EMA 0.997, hard-case aug x3 via the new `--hard-mult`, dark-wall share 0.5 via `--lowcon-dark`, no KD because composite GT is exact).
**Gate per model (CPU, 16 held-out subjects x 14 conditions)**: hard mean MAD improves >= 3 %, mean of the 8 benign conditions regresses <= 10 %, and full-val MAD
(comp, real) regresses <= 3 %; pass -> p3 replaces p2 (p2 kept as `*_p2_pre`), fail -> p2 ships. Result is written to `POLISH.md/json` and the live MoLab card; the
orchestrator hands over to `collect_results.py` (RESULTS.md -> final release) and has a hard deadline so the release can never be skipped. Outcome: see POLISH.md in the final release.

<!-- E9_LIVE_START -->
## E9 - NepMatte v2 Breakthrough (live auto-updated 2026-12-11T23:28:10Z)
Architecture: `PyramidContext` (multi-scale ASPP + global pool) + boundary-aware full-res refinement head + soft-BCE/Dice/boundary-weighted gradient losses + JPEG 4:2:0/dark-on-dark/edge-crop aug + merged **AISegment + P3M-10K** (44,292 train / 20,503 hi-res).

| run | eval step | elapsed | val_comp MAD | val_comp unk | val_real MAD | OOD MAD (vs v1) | OOD unk | OOD IoU |
|---|---|---|---|---|---|---|---|---|
| `nepmatte_v2_l1_p1` | 3500 | 58.98 m | 9.86 | 36.8 | 11.11 | **13.36** (-25.9% vs v1) | 53.3 | **0.9788** |
| `nepmatte_v2_pro_p1` | 3352 | 58.91 m | 3.68 | 19.7 | 8.00 | **10.11** (-43.9% vs v1) | 50.6 | **0.9859** |
| `nepmatte_v2_s1_p1` | 3328 | 58.99 m | 10.25 | 41.5 | 10.99 | **16.84** (-15.6% vs v1) | 61.4 | **0.9713** |
| `nepmatte_v2_s2_p1` | 3314 | 58.66 m | 8.15 | 33.5 | 10.12 | **11.97** (-24.9% vs v1) | 52.2 | **0.9797** |
<!-- E9_LIVE_END -->
