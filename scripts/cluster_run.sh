#!/usr/bin/env bash
# One command on the cluster / GPU machine: environment (first time only), model check, benchmark, report, results zip.
#   TAG=final PRESET=full bash scripts/cluster_run.sh
#   TAG=probe PRESET=smoke bash scripts/cluster_run.sh
#   XAI=1 TAG=final PRESET=full bash scripts/cluster_run.sh     # afterwards also compute explanations (run_xai.py)
# Further arguments go to run_benchmark.py, e.g.:  bash scripts/cluster_run.sh --models tivit ttm --horizons 3
set -euo pipefail
cd "$(dirname "$0")/.."

TAG="${TAG:-$(date +%Y%m%d_%H%M)}"
PRESET="${PRESET:-full}"
DEVICE="${DEVICE:-cuda}"

if [ ! -x .venv/bin/python ]; then
  PRESET="$PRESET" bash scripts/setup_gpu_env.sh
fi
if git lfs version >/dev/null 2>&1; then
  git lfs pull
fi

.venv/bin/python run_benchmark.py --preset "$PRESET" --device "$DEVICE" --tag "$TAG" "$@"
if [ "${XAI:-0}" = "1" ]; then
  .venv/bin/python run_xai.py --tag "$TAG" --device "$DEVICE"
fi
echo "Ergebnisse (ohne Gewichte): outputs/benchmark/${TAG}_ergebnisse.zip"
