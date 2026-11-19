#!/bin/bash
# Generic multi-node/multi-GPU launcher. Resources come from sbatch flags; arguments are `scalefront` args.
#   1 GPU : sbatch --gres=gpu:1 scripts/slurm/torchrun.sbatch train -c configs/training/single_gpu.yaml
#   4 GPU : sbatch --gres=gpu:4 scripts/slurm/torchrun.sbatch train -c configs/training/ddp.yaml
#   2x4   : sbatch --nodes=2 --gres=gpu:4 --exclusive scripts/slurm/torchrun.sbatch train -c configs/training/fsdp.yaml
# Site-specific flags (-A/--account, -p/--partition, --constraint, --qos) are passed on the command line;
# nothing cluster-specific is hardcoded here.
#SBATCH --job-name=sf-torchrun
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
source "${SCALEFRONT_VENV:-$PWD/.venv}/bin/activate"
GPUS=${SLURM_GPUS_ON_NODE:-$(nvidia-smi -L | wc -l)}
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_PORT=$((20000 + SLURM_JOB_ID % 20000))
export SRUN_CPUS_PER_TASK=$SLURM_CPUS_PER_TASK  # Slurm >= 22.05: srun no longer inherits it
export OMP_NUM_THREADS=$(( SLURM_CPUS_PER_TASK / GPUS > 0 ? SLURM_CPUS_PER_TASK / GPUS : 1 ))
export PYTHONUNBUFFERED=1
echo "[sbatch] job=$SLURM_JOB_ID nodes=$SLURM_JOB_NODELIST ($SLURM_NNODES) gpus/node=$GPUS master=$MASTER_ADDR:$MASTER_PORT"
# One torchrun per node (ntasks-per-node=1); each spawns $GPUS workers -> world = nodes x GPUS.
srun --kill-on-bad-exit=1 --ntasks-per-node=1 \
  torchrun --nnodes="$SLURM_NNODES" --nproc_per_node="$GPUS" \
  --rdzv_id="$SLURM_JOB_ID" --rdzv_backend=c10d --rdzv_endpoint="$MASTER_ADDR:$MASTER_PORT" \
  -m scalefront "$@"
