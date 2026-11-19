#!/bin/bash
# Run the repeats of one multi-node benchmark variant (a suite entry with `nodes: N`).
#   sbatch --nodes=2 --gres=gpu:4 --exclusive scripts/slurm/multinode_variant.sbatch scaling_weak ddp_8gpu_2node 3
#SBATCH --job-name=sf-multinode
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
source "${SCALEFRONT_VENV:-$PWD/.venv}/bin/activate"
SUITE=$1; VARIANT=$2; REPS=${3:-3}
GPUS=${SLURM_GPUS_ON_NODE:-4}
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export SRUN_CPUS_PER_TASK=$SLURM_CPUS_PER_TASK  # Slurm >= 22.05: srun no longer inherits it
export OMP_NUM_THREADS=$(( SLURM_CPUS_PER_TASK / GPUS ))
export PYTHONUNBUFFERED=1
for rep in $(seq 0 $((REPS - 1))); do
  ARGS=$(scalefront benchmark --suite "$SUITE" --emit-args "$VARIANT" "$rep")
  export MASTER_PORT=$((20000 + (SLURM_JOB_ID + rep) % 20000))
  mkdir -p "benchmarks/results/$SUITE/$VARIANT/rep$rep"
  echo "[multinode] $SUITE/$VARIANT rep $rep on $SLURM_JOB_NODELIST: $ARGS"
  # shellcheck disable=SC2086
  srun --kill-on-bad-exit=1 --ntasks-per-node=1 \
    torchrun --nnodes="$SLURM_NNODES" --nproc_per_node="$GPUS" \
    --rdzv_id="$SLURM_JOB_ID-$rep" --rdzv_backend=c10d --rdzv_endpoint="$MASTER_ADDR:$MASTER_PORT" \
    -m scalefront $ARGS 2>&1 | tee "benchmarks/results/$SUITE/$VARIANT/rep$rep/stdout.log" || { echo "[multinode] rep $rep failed"; FAILED=1; }
done
exit "${FAILED:-0}"
