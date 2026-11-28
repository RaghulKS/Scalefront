#!/bin/bash
# Diagnose why DDP's gradient all-reduce does not overlap backward compute on PCIe A100 nodes
# (profile trace: compute stream idles for exactly each NCCL kernel). One env change per variant.
#   sbatch -A <account> -p gpu --constraint=ampere --gres=gpu:4 --exclusive scripts/slurm/ddp_overlap_diag.sbatch
#SBATCH --job-name=sf-ddpdiag
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
source "${SCALEFRONT_VENV:-$PWD/.venv}/bin/activate"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
OUT=benchmarks/results/ddp_overlap_diag
nvidia-smi topo -m
run() {  # name, env assignments...
  local name=$1; shift
  echo "=== $name: $*"
  env "$@" torchrun --standalone --nproc_per_node=4 -m scalefront train -c configs/training/bench_medium.yaml \
    -s strategy=ddp -s micro_batch_size=8 -s out_dir=$OUT -s run_name=$name 2>&1 | grep -E "^\[done\]|NCCL INFO (Channel 00|P2P|Using network|comm .* rank 0 nRanks)|Error" | head -20
}
run baseline NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,P2P
run proto_simple NCCL_PROTO=Simple
run max_connections_32 CUDA_DEVICE_MAX_CONNECTIONS=32
run nccl_high_priority TORCH_NCCL_HIGH_PRIORITY=1
run nchannels_2 NCCL_MAX_NCHANNELS=2
run p2p_disabled NCCL_P2P_DISABLE=1
