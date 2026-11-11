#!/bin/bash
# Environment discovery on an allocated node: GPUs, driver, topology, NCCL, and a 2-rank all-reduce.
#   sbatch --gres=gpu:2 scripts/slurm/preflight.sbatch
#SBATCH --job-name=sf-preflight
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
source "${SCALEFRONT_VENV:-$PWD/.venv}/bin/activate"
export PYTHONUNBUFFERED=1
echo "== node: $(hostname)  job: $SLURM_JOB_ID  partition: ${SLURM_JOB_PARTITION:-?}"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv
module -t avail 2>&1 | grep -iE "^(cuda|nccl)" | head || true
scalefront doctor
GPUS=$(nvidia-smi -L | wc -l)
torchrun --standalone --nproc_per_node="$GPUS" -m scalefront comm --sizes-mb 1 64 256 --iters 10 --ops all_reduce
