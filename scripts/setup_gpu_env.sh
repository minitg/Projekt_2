#!/usr/bin/env bash
# One-time environment for a Linux GPU machine / cluster login node:
#   bash scripts/setup_gpu_env.sh
# Options (environment variables):
#   PYTHON=python3.11                     interpreter (>= 3.10), e.g. after `module load python/3.11`
#   TORCH_INDEX_URL=https://download.pytorch.org/whl/cu126   wheel matching the driver (`nvidia-smi`)
#   PRESET=full                           which models to pre-download (smoke/standard/full)
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON="${PYTHON:-python3}"
"$PYTHON" - <<'PY'
import sys
if sys.version_info < (3, 10):
    sys.exit(f"Python >= 3.10 required, found {sys.version.split()[0]}; set PYTHON=... (e.g. after module load)")
PY

"$PYTHON" -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install torch --index-url "${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}"
.venv/bin/python -m pip install -r requirements-benchmark.txt
# granite-tsfm pins torch<2.12 and scikit-learn<1.8, which are not needed for the TTM model code.
.venv/bin/python -m pip install --no-deps granite-tsfm==0.3.12

if git lfs version >/dev/null 2>&1; then
  git lfs install --local
  git lfs pull
else
  echo "git-lfs not installed: downloading and converting the CLIP checkpoint instead"
  .venv/bin/python scripts/download_clip_checkpoint.py
fi

# Weights and dataset in advance, so compute jobs need no internet (run_benchmark ... --local-files-only).
.venv/bin/python run_benchmark.py --stages download data --preset "${PRESET:-full}"

.venv/bin/python - <<'PY'
import torch
print("torch", torch.__version__, "| cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
PY
echo "Next: TAG=probe PRESET=smoke bash scripts/cluster_run.sh"
