# Research notes (prior art -> design decisions)

Written from knowledge of the literature; numbers below are *qualitative recollections of published trends*, not
re-measured here. Anything we rely on is verified in `docs/EXPERIMENTS.md` or listed as an open question.

## 1. Problem framing
ID photos are an unusually *constrained* matting problem: a single, centred, frontal head-and-shoulders subject; flat colour
output; hair/ears/collar edges decide quality; input comes from low-end phone cameras in bad light with other people or
clutter behind. This is closer to **trimap-free portrait matting** than to generic salient-object segmentation or
open-world matting. The usual 2021-2024 trade-off is quality (large ViT/Swin nets) vs. deployability; we aim at the
deployable end without a hand-drawn trimap.

## 2. Prior art that shaped the design
| work | idea we kept | idea we dropped |
|---|---|---|
| MODNet (Ke et al. 2022) | decompose into semantic / detail / fusion branches, trimap-free, real-time portrait | its SE-ratio and low-res-only semantic branch; no deep supervision on unknown band |
| P3M-Net / P3M-10k (Li et al. 2023) | privacy-preserving training, face-blurred data is fine for training; tri-structure of semantic + detail | heavy ViTAE backbones |
| RVM (Lin et al. 2022) | MobileNetV3 encoder + lightweight decoder runs real-time; ConvGRU temporal (video) | recurrence (ID photos are stills) |
| BiRefNet / RMBG family | bilateral reference, high-res supervision, strong teachers for pseudo-labels | size (hundreds of M params) - used only as *optional teacher* |
| FBA / Blur-Fusion (Forte & Pitie) | **foreground colour estimation** so edges composite cleanly on a new colour; Blur-Fusion is a closed-form, GPU-friendly approximation | learned FBA network |
| MobileNetV4 (Qin et al. 2024) | mobile-first universal encoder family (conv-small/medium/large) with excellent latency on CPU/DSP/GPU | hybrid attention variants (hurt delegates) |
| GCA / Laplacian-pyramid & gradient losses | multi-scale Laplacian + Sobel gradient losses sharpen hair edges | adversarial losses (unstable, little gain on soft hair) |
| Deep-supervision / progressive refinement (e.g. CascadePSP-style) | 1/8 -> 1/4 -> 1/2 -> 1/1 logit residual refinement | multi-pass refinement at inference |
| Knowledge distillation for dense prediction | student = same arch, alpha-level L1+Laplacian+gradient KD from a large EMA teacher | feature-level KD (arch mismatch, more code) |

## 3. Deployment research
* **ONNX Runtime** is the single deployment IR: Android (`onnxruntime-android`, XNNPACK/NNAPI EPs), browser (`onnxruntime-web`,
  WASM-SIMD-threads or WebGPU), desktop (CPU EP; DirectML/CoreML optional), plus OpenVINO/TensorRT converters downstream.
  One export covers every target in the brief; LiteRT/TFLite and CoreML conversions remain possible later.
* Ops restricted to Conv/DWConv/BN(folded)/ReLU/bilinear Resize(x2)/Sigmoid/GlobalAvgPool/Mul. Static shapes. No attention,
  no `grid_sample`, no LayerNorm/GELU: these are the ops that fall off NNAPI/XNNPACK/WebGL fast paths on cheap devices.
* Input normalisation baked into the graph; fp16 weights with fp32 I/O; static QDQ int8 (per-channel weights) for CPUs without
  fast fp16 (typical of the Cortex-A53/A55 phones common in the target market). Quality of int8 must be reported per run.

## 4. Why not just ship an existing model?
RMBG/BiRefNet/U2-Net-class models are 5x-100x larger, general-purpose (so they sometimes keep the *wrong* person or a
chair), and not optimised for ID framing. MODNet is small but trained on Western-centric data and has no
foreground-colour decontamination. The hypothesis for the NepMatte contribution is therefore **a domain-specialised
recipe**: (a) ID-photo-aware synthetic composition (flat studio colours, distractor people with zero alpha, camouflage
backgrounds, phone-camera degradations), (b) distillation from a large sibling trained on identical data, (c) edge-first
losses and a cheap full-resolution detail path, (d) Nepali-school data collection loop (docs/DATA.md). Each of (a)-(d)
is an ablation to run (docs/EXPERIMENTS.md); we do not assume they work until measured.

## 5. Open questions / risks
1. Dataset bias: the only large, openly-licensed, *labelled* portrait-matting set we could fetch is AISegment (mostly East-Asian
   web portraits, 600x800 half-body). Skin-tone / dress (daura-suruwal, topi, school uniform) / lighting coverage for Nepal must
   come from consented local collection or controlled augmentation. This is the biggest accuracy risk.
2. Alpha labels in AISegment are annotator-quality, not Adobe-Composition-1k-grade; hair-strand fidelity is bounded by labels.
3. int8 may hurt thin-hair alpha; the export pipeline reports int8 vs fp32 deltas but nothing is assumed.
4. Real low-end-phone latency is unmeasured (we only have x86 numbers); `docs/BENCHMARKING.md` defines the device protocol.
5. Licences: several convenient datasets are NC/ND/unknown (docs/DATA.md); the shipped weights' licence depends on what is used.
