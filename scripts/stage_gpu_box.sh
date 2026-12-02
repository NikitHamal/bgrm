#!/usr/bin/env bash
# Stage a fresh GPU box in ~10-15 minutes. Run FIRST, then `python scripts/run_session.py`.
#   HF_TOKEN_FILE=/tmp/hf_token DATA_REPO=NikitHamal/nepmatte-data-v1 bash scripts/stage_gpu_box.sh
# Tokens are read from files in /tmp and never written into the repo.
set -euo pipefail
cd "$(dirname "$0")/.."
DATA=${DATA:-/data/stores}
DATA_REPO=${DATA_REPO:-NikitHamal/nepmatte-data-v1}
export HF_TOKEN=$(cat "${HF_TOKEN_FILE:-/tmp/hf_token}" 2>/dev/null || echo "")
export HF_HUB_ENABLE_HF_TRANSFER=1
mkdir -p "$DATA" /data/runs

echo "== python deps"
python -c "import torch,sys;print('torch',torch.__version__,'cuda',torch.version.cuda, torch.cuda.is_available())"
pip install -q -r requirements.txt hf_transfer 2>&1 | tail -2
python - <<'EOF'
import torch
assert torch.cuda.is_available(), "CUDA not available: need a PyTorch build with Blackwell (sm_120) support, e.g. pip install torch --index-url https://download.pytorch.org/whl/cu128"
print("GPU:", torch.cuda.get_device_name(0))
EOF

echo "== prepared data from HF ($DATA_REPO)"
if [ ! -f "$DATA/train.json" ]; then
  hf download "$DATA_REPO" --repo-type dataset --local-dir "$DATA" 2>&1 | tail -3 || huggingface-cli download "$DATA_REPO" --repo-type dataset --local-dir "$DATA"
fi
python scripts/verify_data.py --data "$DATA"

echo "== warm timm encoder weights"
python scripts/prefetch_weights.py
echo "STAGED OK -> python scripts/run_session.py --total-min <remaining> --data $DATA --runs /data/runs"
