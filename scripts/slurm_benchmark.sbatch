#!/bin/bash
# SLURM job for the faculty cluster. Submit from the repository root after a one-time `bash scripts/setup_gpu_env.sh`
# on a login node (compute nodes often have no internet):
#   TAG=final PRESET=full sbatch scripts/slurm_benchmark.sbatch
# Partition, account and limits are cluster-specific; adjust the lines below.
#SBATCH --job-name=rain-benchmark
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --output=slurm-%j.out
##SBATCH --partition=gpu

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
export TAG="${TAG:-slurm_${SLURM_JOB_ID:-local}}"
bash scripts/cluster_run.sh "$@"
