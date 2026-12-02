# GPU session runbook (RTX PRO 6000 Blackwell, 96 GB, 11 h 50 m)

Goal: from "instance up" to "training at full utilisation" in <= ~15 minutes, then zero human decisions until the end.

## T-0: before the clock starts (already done by prep)
* Code: `github.com/NikitHamal/bgrm` (public; live demo + training dashboard at https://nikithamal.github.io/bgrm/). Data: compact raw pairs (~4 GB: JPEG + 8-bit alpha PNG) as assets of the private release
  `data-v1` (HF private storage was full, so HF is not used for data). `stage_gpu_box.sh` downloads them in parallel, fetches COCO-val + DTD
  for backgrounds, and builds the memmap stores with all CPU cores (a few minutes).
* Tokens live only in `/tmp/gitenv.sh` (GitHub PAT helper) and `/tmp/hf_token` (optional checkpoint upload); never in the repo.

## Minute 0-15: stage
```bash
git clone https://github.com/NikitHamal/bgrm && cd bgrm       # (GIT_ASKPASS helper or gh auth)
bash scripts/stage_gpu_box.sh                                 # deps, CUDA check, data download+verify, weight warm-up
```
If torch lacks Blackwell support: `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128`.

## Minute ~15: launch everything
```bash
nohup python scripts/run_session.py --total-min 710 --elapsed-min 15 --data /data/stores --runs /data/runs \
      --hf-repo NikitHamal/nepmatte > /data/session.log 2>&1 &
tail -f /data/session.log
```
`run_session.py` does: preflight (~4 min: all trainers concurrently, both L1 stages, with/without `torch.compile`) -> P1 -> P2 -> final.
Every trainer is wall-clock-budgeted and self-terminating; checkpoints every 10 min (atomic, resumable: re-run the same command
and each trainer resumes from `last.pt`); EMA weights are uploaded to HF every checkpoint.

## What to watch
* `grep EVAL /data/runs/*/stdout.log` - val/ood metrics every 25 min.
* `nvidia-smi dmon` - utilisation should be >90%; if a trainer is data-bound raise `--workers` in `PLAN` (run_session.py).
* `/data/runs/RESULTS.md` - produced at the end (metrics + ORT-CPU latency of the exported ONNX files).

## Outputs (per run dir `/data/runs/<preset>_p2/`)
`ema.pt`, `final_metrics.json`, `onnx/<name>_<HxW>.{fp32,fp16,int8}.onnx` (+ `.export.json` with parity & sizes).

## If something breaks
| symptom | action |
|---|---|
| preflight fails | read the printed tail; nothing has been wasted but ~2 min |
| one trainer crashes | re-run `python -m nepmatte.train ...` with the same `--out` (resumes), others continue |
| OOM | lower batch in `PLAN` (L1 uses ~20-30 GB at 64x768x576 est.; unverified on this GPU) |
| session is shortened | `kill -TERM <pid>` - trainers save `last.pt`/`ema.pt` on SIGTERM; run `python -m nepmatte.export <ema.pt> --calib /data/stores/val` |
