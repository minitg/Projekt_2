#!/usr/bin/env bash
# Environment for the GPU machine. Usage: bash scripts/setup_gpu_env.sh
# Pick the torch wheel that matches the driver (`nvidia-smi` prints the supported CUDA version):
#   TORCH_INDEX_URL=https://download.pytorch.org/whl/cu126 bash scripts/setup_gpu_env.sh
set -euo pipefail
cd "$(dirname "$0")/.."

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch --index-url "${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}"
python -m pip install -r requirements-benchmark.txt
# granite-tsfm pins torch<2.12 and scikit-learn<1.8, which are not needed for the TTM model code.
python -m pip install --no-deps granite-tsfm==0.3.12

git lfs install
git lfs pull
python - <<'PY'
import torch
print("torch", torch.__version__, "| cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
PY
echo "Next: python run_benchmark.py --preset smoke --device cuda"
