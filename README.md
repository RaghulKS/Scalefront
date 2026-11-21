# Scalefront

Distributed Transformer training infrastructure in PyTorch: DDP and FSDP2 data parallelism, mixed
precision, Distributed Checkpoint (DCP) save/resume with crash-consistency checks, SLURM multi-node
launch, and a benchmark harness that turns raw run logs into plots and a static report.

Everything here was run on real hardware: CPU (Windows, WSL, GitHub Actions) and up to 2 nodes × 4
NVIDIA A100-PCIE-40GB on the Rutgers Amarel cluster. Every number below links to the raw JSON it came
from. Where something was not measured, it says so.

**What this project answers:** where the time and memory go when a decoder-only Transformer is
trained on 1 → 8 GPUs, which engineering levers actually move throughput, memory or recovery cost, and
whether those levers leave convergence unchanged.

## Contents
- [Architecture](#architecture) · [Training modes](#supported-training-modes) · [Quickstart](#quickstart-cpu)
- [GPU and SLURM](#gpu-and-slurm) · [Checkpoint recovery](#checkpoint-recovery)
- [Results](#results) · [Methodology](#benchmark-methodology) · [Testing](#testing)
- [Trade-offs](#engineering-trade-offs) · [Limitations](#limitations) · [Further scaling](#what-larger-scale-would-need)

## Architecture

```mermaid
flowchart LR
  cfg[YAML config + overrides<br/>typed, validated] --> launch
  subgraph launch[Launch]
    cli[scalefront CLI] --> tr[torchrun<br/>c10d rendezvous]
    sb[sbatch + srun<br/>one torchrun per node] --> tr
  end
  tr --> rt
  subgraph rt[One process per GPU]
    dist[process group<br/>NCCL / gloo<br/>DDP or FSDP2]
    data[resumable sampler<br/>DataLoader + CUDA prefetch]
    loop[Trainer<br/>AMP, accumulation, clipping]
    data --> loop
    dist --> loop
  end
  loop --> ck[DCP shards<br/>+ sha256 manifest]
  ck -->|resume / reshard| loop
  loop --> met[JSONL metrics<br/>CUDA events, profiler traces]
  met --> bench[benchmark runner<br/>repeats, medians]
  bench --> rep[report<br/>PNG + HTML + markdown]
```

| Component | Module | Notable decisions |
|---|---|---|
| Model | `model.py` | RoPE, causal SDPA (Flash/mem-efficient kernels), SwiGLU, RMSNorm; activation checkpointing inside each block so FSDP hooks wrap the recompute |
| Data | `data.py` | World-size-invariant sampler: W ranks × micro-batch B consume exactly what 1 process with W·B consumes, which makes multi-GPU runs testable against single-process runs; exact mid-epoch resume |
| Runtime | `distributed.py`, `train.py` | One trainer loop for single/DDP/FSDP2; explicit backend (never falls back from NCCL to gloo); `no_sync` / `set_requires_gradient_sync` during accumulation |
| Checkpoints | `checkpoint.py` | DCP with parallelism-agnostic state dicts (FSDP checkpoint → DDP or single resume); atomic publish by rename; per-rank sha256 manifest; auto-resume skips corrupt checkpoints |
| Measurement | `metrics.py`, `profiling.py`, `comm.py` | Throughput timed at synchronized points; CUDA-event phase breakdown; profiler-trace comm/compute overlap; nccl-tests-style bus bandwidth |
| Orchestration | `slurm.py`, `benchmark.py`, `scripts/slurm/` | sbatch rendering, job registry, log diagnosis; one-variable ablation suites with repeats and honest OOM/timeout status |

More: [architecture](docs/architecture.md) · [distributed training](docs/distributed-training.md) ·
[checkpointing](docs/checkpoint-recovery.md) · [performance engineering](docs/performance-engineering.md) ·
[ADRs](docs/decisions/).

## Supported training modes

| Mode | Status | Evidence |
|---|---|---|
| Single process, CPU | CPU-validated | `tests/test_train.py`, CI |
| Single GPU (FP32 / BF16 / FP16) | Hardware-validated (A100) | [precision](benchmarks/results/precision/suite_summary.json), [GPU tests](benchmarks/results/gpu_tests/) |
| Multi-process CPU DDP / FSDP2 (gloo, 2 and 4 ranks) | CPU-validated | `tests/test_distributed.py`, CI |
| Multi-GPU DDP / FSDP2 (NCCL, one node) | Hardware-validated (A100) | `test_gpu.py` 2-GPU equivalence, scaling suites |
| Multi-node DDP / FSDP2 (2 × 4 A100, SLURM) | see [progress](docs/progress.md) | scaling suites |
| Crash → resume, torchrun auto-restart, FSDP→DDP reshard | CPU-validated; GPU crash/resume hardware-validated | `test_distributed.py`, `test_gpu.py`, [recovery](benchmarks/results/recovery/) |

The full capability table with validation levels is in [docs/progress.md](docs/progress.md).

## Quickstart (CPU)

Python ≥ 3.10. No GPU needed.

```bash
git clone https://github.com/RaghulKS/Scalefront && cd Scalefront
pip install -e ".[dev,report]"          # or: uv sync --all-extras

scalefront doctor                        # environment report: torch, CUDA, NCCL, devices
scalefront train -c configs/training/cpu_smoke.yaml              # tiny model, ~10 s, checkpoints at 30/60
scalefront resume -c configs/training/cpu_smoke.yaml --checkpoint auto -s max_steps=80
scalefront report --results benchmarks/results --out /tmp/report # rebuild the report from the raw results
```

Multi-process on CPU (Linux/WSL; Windows torch wheels lack the libuv TCPStore torchrun needs):

```bash
torchrun --standalone --nproc_per_node=2 -m scalefront train -c configs/training/cpu_smoke.yaml \
  -s strategy=fsdp -s run_name=fsdp_cpu -s checkpoint.dir=runs/fsdp_cpu/checkpoints
```

Every run writes `runs/<name>/metrics.jsonl` (one record per log interval) and `summary.json`.

## GPU and SLURM

```bash
scalefront train -c configs/training/single_gpu.yaml
torchrun --standalone --nproc_per_node=4 -m scalefront train -c configs/training/fsdp.yaml
scalefront profile -c configs/training/profile.yaml            # torch.profiler trace + overlap summary
torchrun --standalone --nproc_per_node=4 -m scalefront comm --sizes-mb 1 16 256  # all-reduce / all-gather / reduce-scatter busbw
```

On a SLURM cluster (account, partition and GPU type come from your config; nothing is hard-coded):

```bash
scalefront slurm render   configs/slurm/amarel_multinode_8gpu.yaml       # inspect the sbatch script
scalefront slurm submit   configs/slurm/amarel_multinode_8gpu.yaml
scalefront slurm status   <JOB_ID>
scalefront slurm diagnose <JOB_ID>      # scans logs for NCCL timeouts, OOM, rendezvous failures
sbatch --gres=gpu:4 --exclusive scripts/slurm/benchmark.sbatch scaling_strong   # run a whole suite
```

Multi-node launch runs one `torchrun` per node (`srun --ntasks-per-node=1`) with c10d rendezvous on the
first host ([ADR 0004](docs/decisions/0004-slurm-launch.md)). Cluster setup: [docs/amarel-setup.md](docs/amarel-setup.md).

## Checkpoint recovery

```bash
# crash rank 1 at step 45, then resume from the newest valid checkpoint
torchrun --standalone --nproc_per_node=2 -m scalefront train -c configs/training/cpu_smoke.yaml \
  -s strategy=ddp -s fail_at_step=45 -s fail_rank=1        # exits non-zero; last checkpoint is step 30
torchrun --standalone --nproc_per_node=2 -m scalefront resume -c configs/training/cpu_smoke.yaml \
  -s strategy=ddp --checkpoint auto
```

A checkpoint is published only after every rank's shards are written, hashed into a manifest and the
directory is atomically renamed. `resume --checkpoint auto` validates hashes and skips a corrupted
newest checkpoint. Resumed runs match uninterrupted ones bitwise on CPU and within 1e-5 on GPU. Details
and failure-injection matrix: [docs/checkpoint-recovery.md](docs/checkpoint-recovery.md).

## Results

Single-GPU results are in [benchmarks/reports/results.md](benchmarks/reports/results.md) (generated). Scaling, convergence and recovery results are being collected.

## Benchmark methodology

- One variable per ablation; everything else fixed by the suite's base config
  ([configs/experiments/](configs/experiments/)).
- 3 repeats per variant, medians reported with min–max. OOMs and timeouts are recorded as results, not
  dropped.
- Throughput = global tokens ÷ rank-0 wall time between synchronized log points, after warm-up
  intervals are discarded. Phase breakdowns use CUDA events in a separate `timing=breakdown` mode
  because the extra syncs perturb overlap.
- Scaling suites use exclusive whole nodes; strong scaling fixes the global batch, weak scaling fixes
  the per-GPU batch.
- MFU is an estimate: analytic FLOPs (6N + 12·L·d·T per token) over datasheet peak.

Full methodology and threats to validity: [docs/benchmark-methodology.md](docs/benchmark-methodology.md).

## Testing

```bash
pytest -q                     # unit + single-process integration (any OS); + torchrun/gloo tests on Linux
pytest -q tests/test_gpu.py   # CUDA/NCCL tests (needs ≥ 2 GPUs for the NCCL ones)
ruff check src tests && mypy
```

The distributed tests are real `torchrun` runs, not mocks. They check that 2- and 4-rank DDP/FSDP2
training matches single-process training weight-for-weight, that crash-and-resume matches an
uninterrupted run, that torchrun's automatic restart recovers, and that an FSDP checkpoint resumes
under DDP and single-process. CI runs all of them on every push, plus ruff, mypy, a CLI demo and
gitleaks.

## Reproducibility

- Dependency ranges in `pyproject.toml`; runs record the exact torch/CUDA/NCCL versions used.
- Each run records the git commit, torch/CUDA/NCCL versions, device names, world size and full resolved
  config in `summary.json`.
- Seeds are fixed. Data order is a function of (seed, epoch) only, independent of world size.
- `scalefront report` rebuilds every plot and table from `benchmarks/results/`.

## Engineering trade-offs

- **FSDP2 over FSDP1**: per-parameter DTensor sharding composes with DCP and needs no flat-param
  bookkeeping ([ADR 0001](docs/decisions/0001-fsdp2-and-dcp.md)).
- **Synchronous checkpoints**: simpler crash-consistency story; cost is measured, not hidden.
- **Restart-based fault tolerance** instead of elastic membership: on a SLURM allocation, a failed node
  means requeue anyway.
- **Measured before tuned**: several "standard" optimizations (data-loader workers, pinned memory, CUDA
  prefetch) did nothing on this workload, and the report says so.

## Limitations

Data parallelism only (no tensor/pipeline/sequence parallelism), no meta-device init, no async
checkpointing, PCIe A100s without NVLink, small cluster scale. Full list:
[docs/limitations.md](docs/limitations.md).

## What larger scale would need

See the last section of [docs/engineering-report.md](docs/engineering-report.md): hybrid sharding
(HSDP) to keep all-gathers inside a node, tensor parallelism once a layer stops fitting, async and
incremental checkpointing, meta-device init, and failure detection that doesn't wait for a collective
timeout.

## License

MIT. Datasets are downloaded by `scalefront prepare-data` from their original sources and are not
redistributed here (TinyStories: CDLA-Sharing-1.0).
