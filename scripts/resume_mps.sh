#!/usr/bin/env bash
# Re-launch the running phase-2 trainers under CUDA MPS (local unix-socket daemon, NO network service) so the five
# concurrent trainers share the GPU with real kernel concurrency instead of 5-way time slicing (GPU sat at ~290 W / 600 W).
# Safe: trainers save last.pt + ema.pt on SIGTERM and resume (step/elapsed/optimizer/EMA) on relaunch.
#   bash scripts/resume_mps.sh <minutes-budget-per-trainer> [mps|nomps]
set -uo pipefail
BUDGET=${1:-298}
MODE=${2:-mps}
RUNS=/data/runs; DATA=/data/stores; PY=/tmp/uv-venv/bin/python
cd /data/repo
T=$RUNS/nepmatte_l1_p1/ema.pt

# 1. find trainer leaders (children of the orchestrator; dataloader workers are grandchildren), then stop the orchestrator
ORCH=$(pgrep -f "scripts/[r]un_session.py" | head -1)
LEADERS=""
[ -n "$ORCH" ] && LEADERS=$(pgrep -P "$ORCH" -f "nepmatte.train")
# idempotent re-run: orchestrator already gone -> trainers are already stopped
echo "orchestrator=$ORCH trainers: $LEADERS"
[ -n "$ORCH" ] && kill -9 "$ORCH"
# 2. SIGTERM the leaders only: they checkpoint (last.pt + ema.pt) and leave
for p in $LEADERS; do kill -TERM "$p"; done
for i in $(seq 1 150); do
  alive=0; for p in $LEADERS; do st=$(awk '{print $3}' /proc/$p/stat 2>/dev/null); [ -n "$st" ] && [ "$st" != Z ] && alive=1; done
  [ $alive = 0 ] && break; sleep 4
done
if [ $alive = 1 ]; then echo "trainers did not stop in time; aborting relaunch"; exit 1; fi
echo "trainers stopped after $((i*4)) s"; sleep 3

# 3. MPS daemon (local pipe dir only)
if [ "$MODE" = mps ]; then
  export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps CUDA_MPS_LOG_DIRECTORY=/tmp/mpslog
  mkdir -p /tmp/mps /tmp/mpslog
  nvidia-cuda-mps-control -d && echo "mps daemon up"
  sleep 2
fi
export PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

run() { # preset workers batch extra...
  local pre=$1 wk=$2 b=$3; shift 3
  nohup $PY -m nepmatte.train --preset nepmatte_$pre --out $RUNS/nepmatte_${pre}_p2 --data $DATA --minutes $BUDGET \
    --batch $b --workers $wk --eval-every-min 25 --ckpt-every-min 10 "$@" --compile \
    >> $RUNS/nepmatte_${pre}_p2/stdout.log 2>&1 < /dev/null &
  echo "$pre pid $!"
}
S2=(--lr 1e-3 --warmup-min 2 --hi-frac 0.0 --teacher $T --kd 0.6)
run l1 6 64 --lr 1e-3 --warmup-min 2 --hi-frac 0.12 --init $RUNS/nepmatte_l1_p1/ema.pt
run s2 5 64 "${S2[@]}" --init $RUNS/nepmatte_s2_p1/ema.pt
run s1 5 64 "${S2[@]}" --init $RUNS/nepmatte_s1_p1/ema.pt
run s0 4 80 "${S2[@]}" --init $RUNS/nepmatte_s0_p1/ema.pt
run l0 4 48 --teacher $T --kd 0.6 --hi-frac 0.1
wait_pids=$(jobs -p | tr '\n' ' ')
echo "launched: $wait_pids"
# 4. final phase replacement for the killed orchestrator: when all trainers are done, collect results
wait $wait_pids
$PY scripts/collect_results.py --runs $RUNS --data $DATA --out $RUNS/RESULTS.md
echo "[done] $(date)"
