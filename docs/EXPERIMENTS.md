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

## Not yet run (needs the GPU session)
Everything in docs/DESIGN.md "Ablations", the L-family training, distillation gains, int8 vs fp32 quality, comparison against MODNet/RVM/P3M-Net/BiRefNet,
torch.compile and bf16 behaviour on Blackwell (preflight tests these), any real-device latency, the web/Android apps.
