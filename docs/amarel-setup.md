# Running on Rutgers Amarel (or any SLURM cluster)

Values below were discovered on Amarel on 2026-12-06 with `sinfo`, `sacctmgr` and a preflight job.
Treat them as examples and verify for your own account; nothing in the templates hardcodes them.

| Item | Observed value | How to check |
|---|---|---|
| Account / QoS | `general` / `normal` (partition QoS `gpu`) | `sacctmgr -nP show assoc user=$USER format=account,partition,qos` |
| GPU partition | `gpu` (3-day limit) | `sinfo -p gpu -o "%P %l %D %G"` |
| GPU nodes | A100-PCIE-40GB ×4 (`ampere`), L40S-48GB ×3-4 (`adalovelace`), V100 ×2 (`volta`) | `sinfo -p gpu -N -o "%N %G %f"` |
| Intra-node GPU link | PCIe (`NODE` in `nvidia-smi topo -m`), **no NVLink** | preflight job |
| Inter-node | HDR/NDR InfiniBand (`mlx5_0`) | node features `hdr` / `ndr` |
| Driver | 580.126.09 (CUDA 13.0) | preflight |
| Sharing | GPU nodes run other users' jobs concurrently | `nvidia-smi` inside a job |

## One-time setup (login node: light I/O only)

```bash
ssh <netid>@amarel.rutgers.edu
python3 -m pip install --user uv                  # login node python is 3.9; uv brings 3.11
mkdir -p /scratch/$USER && cd /scratch/$USER
git clone https://github.com/RaghulKS/Scalefront scalefront && cd scalefront
export UV_CACHE_DIR=/scratch/$USER/.uv-cache
bash scripts/slurm/setup_env.sh                   # .venv with torch 2.15.0 (bundled CUDA 13.2 + NCCL)
mkdir -p logs
```

`--compile-bytecode` in `setup_env.sh` matters on GPFS: without it, the first `import torch` in a job
compiled `.pyc` files for ~5 minutes.

## Jobs

Never run training on login nodes. Every command below goes through `sbatch`.

```bash
A="-A general -p gpu"
sbatch $A --gres=gpu:2 scripts/slurm/preflight.sbatch                     # environment discovery + NCCL check
sbatch $A --constraint=ampere scripts/slurm/gpu_tests.sbatch              # CUDA/NCCL test suite (2 GPUs)
sbatch $A --gres=gpu:1 scripts/slurm/torchrun.sbatch train -c configs/training/single_gpu.yaml
sbatch $A --gres=gpu:4 --constraint=ampere scripts/slurm/torchrun.sbatch train -c configs/training/ddp.yaml
sbatch $A --nodes=2 --gres=gpu:4 --constraint=ampere --exclusive scripts/slurm/torchrun.sbatch \
       train -c configs/training/fsdp.yaml                                 # multi-node
sbatch $A --gres=gpu:4 --constraint=ampere --exclusive scripts/slurm/benchmark.sbatch precision
sbatch $A --array=0-3%2 scripts/slurm/sweep_array.sbatch configs/training/single_gpu.yaml sweep.txt
```

Or describe a job in YAML and let the orchestration layer render, submit and track it:

```bash
scalefront slurm render configs/slurm/amarel_ddp_4gpu.yaml       # inspect the generated sbatch
scalefront slurm submit configs/slurm/amarel_ddp_4gpu.yaml       # -> job id, recorded in .scalefront/jobs.jsonl
scalefront slurm status <id>; scalefront slurm logs <id>; scalefront slurm diagnose <id>; scalefront slurm cancel <id>
```

## Benchmark hygiene on a shared cluster

- Request whole nodes (`--exclusive`) or all 4 GPUs of a node for scaling and throughput suites: other
  tenants' jobs share PCIe, host memory bandwidth and CPU otherwise.
- `benchmark.sbatch` logs `nvidia-smi` at start so co-tenancy is visible in the evidence.
- Pin the GPU type with `--constraint` so suites are not split across A100 and L40S nodes.

## Moving results back

Results are small JSON/JSONL files under `benchmarks/results/<suite>/`; checkpoints and traces stay on
scratch (git-ignored). From a workstation: `rsync -av <netid>@amarel.rutgers.edu:/scratch/<netid>/scalefront/benchmarks/results/ benchmarks/results/`.
