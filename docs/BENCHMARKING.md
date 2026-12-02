# Benchmark protocol

## Accuracy (produced by `scripts/collect_results.py`)
Held-out AISegment groups (comp + real), OOD real photos, and (when it exists) `NepID-Bench` held-out schools. Report MAD, MSE, SAD,
Grad, unknown-band MAD, edge MAD, IoU; per-skin-tone/per-school splits for NepID-Bench. Compare to: MODNet, RVM (single frame),
P3M-Net, RMBG-1.4/2.0, BiRefNet-portrait using their public weights on the *same* held-out images at their native resolutions
(wrapper scripts to be added; licence permitting).

## Latency/size (`python -m nepmatte.bench`, `collect_results.py`)
x86 ORT-CPU at 1/2/4 threads is a proxy only. Real targets, fixed protocol:
* Android: 3 devices minimum - ~2 GB RAM Cortex-A53/A55 class, mid (Snapdragon 6xx/7xx or Helio G), flagship; ORT Mobile XNNPACK vs NNAPI;
  fp16/int8/fp32; 50 warm + 200 timed runs, report p50/p95, peak RSS, battery/thermal after 100 consecutive photos.
* Browser: Chrome/Firefox/Safari, WASM (1/4 threads) vs WebGPU, on a mid-range CPU-only laptop; cold-load time of the .onnx too.
* Desktop: Windows/Linux/macOS CPU EP threads 1/4/all; with and without `Matter(refine=True)` guided filter.
Budget targets (hypotheses, to be confirmed): S1 < 150 ms on a mid-range phone, S0 < 150 ms on a low-end phone,
L1 < 1.5 s on a CPU-only mid-range laptop at 768x576.
