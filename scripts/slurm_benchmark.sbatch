#!/bin/bash
# SLURM job for the faculty cluster. First, once on a login node (internet): bash scripts/setup_gpu_env.sh
# Then submit from the repository root:
#   TAG=final PRESET=full sbatch scripts/slurm_benchmark.sbatch
# The job uses only pre-downloaded weights (--local-files-only). If the time limit ends the job,
# submit the same command again with the same TAG: finished parts are skipped.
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
bash scripts/cluster_run.sh --local-files-only --threads "${SLURM_CPUS_PER_TASK:-8}" "$@"
