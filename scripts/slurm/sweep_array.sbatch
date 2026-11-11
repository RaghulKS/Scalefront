#!/bin/bash
# Parameter sweep as a job array: one line of `scalefront train` overrides per array task.
#   sbatch --array=0-$(( $(wc -l < sweep.txt) - 1 ))%4 scripts/slurm/sweep_array.sbatch configs/training/single_gpu.yaml sweep.txt
# sweep.txt line example:  -s lr=3e-4 -s micro_batch_size=16 -s run_name=lr3e-4_mb16
#SBATCH --job-name=sf-sweep
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
source "${SCALEFRONT_VENV:-$PWD/.venv}/bin/activate"
LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$2")
echo "[sweep] task=$SLURM_ARRAY_TASK_ID args: $LINE"
# shellcheck disable=SC2086
scalefront train -c "$1" $LINE
