#!/usr/bin/env bash
# Stage a fresh GPU box in ~10-15 minutes. Run FIRST, then `python scripts/run_session.py`.
#   bash scripts/stage_gpu_box.sh
# Tokens are read from files in /tmp (/tmp/gitenv.sh for GitHub, /tmp/hf_token optional) and never written into the repo.
set -euo pipefail
cd "$(dirname "$0")/.."
DATA=${DATA:-/data/stores}
RAW=${RAW:-/data/raw}
export HF_TOKEN=$(cat "${HF_TOKEN_FILE:-/tmp/hf_token}" 2>/dev/null || echo "")
export HF_HUB_ENABLE_HF_TRANSFER=1
mkdir -p "$DATA" /data/runs "$RAW/dl" "$RAW/bg"

echo "== python deps"
pip install -q -r requirements.txt hf_transfer 2>&1 | tail -2
python - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.version.cuda)
assert torch.cuda.is_available(), "CUDA not available: need a PyTorch build with Blackwell (sm_120) support, e.g. pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128"
print("GPU:", torch.cuda.get_device_name(0))
PY

echo "== raw data (private GitHub release data-v1, ~4 GB) + backgrounds -> stores"
if [ ! -f "$DATA/train.json" ]; then
  python scripts/fetch_release.py "$RAW/dl" &
  (cd "$RAW/bg" && curl -sL -o val2017.zip http://images.cocodataset.org/zips/val2017.zip && unzip -q -o val2017.zip && rm val2017.zip) &
  (cd "$RAW/bg" && curl -sL -o dtd.tgz https://www.robots.ox.ac.uk/~vgg/data/dtd/download/dtd-r1.0.1.tar.gz && tar xzf dtd.tgz && rm dtd.tgz) &
  wait
  cat "$RAW"/dl/nepmatte_raw_compact.tar.part* | tar x -C "$RAW/.."   # archive root is raw/
  python scripts/prepare_data.py --raw "$RAW" --out "$DATA" --hi-frac 0.3
  python scripts/prepare_backgrounds.py --raw "$RAW/bg" --out "$DATA"
fi
python scripts/verify_data.py --data "$DATA"

echo "== warm timm encoder weights"
python scripts/prefetch_weights.py
echo "STAGED OK -> python scripts/run_session.py --total-min 710 --elapsed-min <minutes used> --data $DATA --runs /data/runs"
