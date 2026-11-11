#!/bin/bash
# Run one benchmark suite on a single node (the runner spawns torchrun per variant).
#   sbatch --gres=gpu:4 --exclusive scripts/slurm/benchmark.sbatch precision
#SBATCH --job-name=sf-bench
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
source "${SCALEFRONT_VENV:-$PWD/.venv}/bin/activate"
export PYTHONUNBUFFERED=1
nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv  # record co-tenancy at start
scalefront benchmark --suite "$1" "${@:2}"
