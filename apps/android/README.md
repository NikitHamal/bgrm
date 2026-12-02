# NepMatte Android (Kotlin + Jetpack Compose) - reference app

**Status: source-complete reference, not compiled or run on a device in this repo's history yet.** Treat the first
`./gradlew assembleDebug` as an integration step; the ONNX I/O contract it relies on *is* tested (tests/test_export_infer.py).

1. Train/export (see ../../docs/GPU_RUNBOOK.md) and copy e.g. `nepmatte_s1_512x384.fp16.onnx` to `app/src/main/assets/`.
2. `MatteEngine("<asset name>")`: reads the static H/W from the model, letterboxes, runs ONNX Runtime Mobile
   (XNNPACK by default, NNAPI opt-in), upsamples alpha to the source size.
3. Pick the model by device class: S0 (<=2 GB RAM / old SoC), S1 (default), S2 (>=6 GB / flagship). Benchmark on real devices
   with `docs/BENCHMARKING.md` before fixing the mapping; ARM numbers differ from the x86 numbers in docs/results.
4. fp16 files keep fp32 I/O (`keep_io_types`), so the app code is identical for fp32/fp16/int8 artefacts. Prefer the int8 QDQ file on
   devices without fast fp16 (most Cortex-A53/A55 class phones) *after* checking `val` metrics of the int8 file in RESULTS.md.
