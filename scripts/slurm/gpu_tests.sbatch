#!/bin/bash
# Hardware validation: CUDA/NCCL test suite on one node with 2 GPUs.
#SBATCH --job-name=sf-gputests
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
source "${SCALEFRONT_VENV:-$PWD/.venv}/bin/activate"
scalefront doctor
mkdir -p benchmarks/results/gpu_tests
python -m pytest tests/test_gpu.py -v -rs --junitxml="benchmarks/results/gpu_tests/junit-${SLURM_JOB_ID}.xml" \
  -p no:cacheprovider 2>&1 | tee "benchmarks/results/gpu_tests/pytest-${SLURM_JOB_ID}.log"
