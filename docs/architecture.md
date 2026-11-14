# Architecture

Scalefront is a small, single-purpose training stack: one `Trainer` drives single-process, DDP and FSDP2
execution, and everything else (launching, checkpointing, measurement, reporting) is built around it.
Every subsystem is one module in `src/scalefront/`.

```mermaid
flowchart LR
  cfg[YAML config + -s overrides<br/>config.py: typed, validated] --> launch
  subgraph launch[Launch]
    cli[scalefront CLI] --> tr[torchrun<br/>c10d rendezvous]
    sb[sbatch + srun<br/>slurm.py, scripts/slurm] --> tr
  end
  tr --> rt
  subgraph rt[Distributed runtime: one process per GPU]
    dist[distributed.py<br/>PG init, NCCL/gloo, DDP / FSDP2 wrap]
    data[data.py<br/>sampler, DataLoader, CUDA prefetch]
    model[model.py<br/>Transformer]
    loop[train.py<br/>Trainer loop: AMP, accumulation, clipping]
    data --> loop --> model
    dist --> loop
  end
  loop --> ck[checkpoint.py<br/>DCP shards + manifest]
  ck -->|resume| loop
  loop --> met[metrics.py / profiling.py<br/>JSONL, CUDA events, traces]
  met --> bench[benchmark.py<br/>suites, repeats, aggregation]
  bench --> rep[report.py<br/>PNG + HTML]
```

## Modules

| Module | Responsibility | Key decisions |
|---|---|---|
| `config.py` | Dataclass schema, YAML + dotted overrides, presets, validation | Rejects misleading combinations (NCCL on CPU, FP16+FSDP, pinning on CPU, persistent workers with 0 workers) instead of silently "fixing" them |
| `model.py` | Decoder-only LM: RMSNorm, RoPE, causal SDPA, SwiGLU | Activation checkpointing lives *inside* `Block.forward` so FSDP hooks wrap the recompute; FLOPs/token accounting for MFU estimates |
| `data.py` | Synthetic + memmapped token datasets, sampler, `TrainStream` | World-size-invariant sharding ([ADR 0002](decisions/0002-sampler-sharding.md)); exact resume; side-stream H2D prefetch with position tags |
| `distributed.py` | Process-group lifecycle, collectives, DDP / FSDP2 wrapping | Explicit backend choice with no silent fallback; per-block `fully_shard`; last block not resharded |
| `train.py` | `Trainer` | Same loop for all strategies; `no_sync` / `set_requires_gradient_sync` during accumulation; fault injection; OOM summary |
| `checkpoint.py` | DCP save/load, manifest, validation, retention | Atomic publish by rename; per-rank parallel sha256; parallelism-agnostic state dicts ([ADR 0001](decisions/0001-fsdp2-and-dcp.md)) |
| `metrics.py` | Timers, memory, utilization, MFU estimate, scaling math | Two timing modes ([ADR 0003](decisions/0003-measurement-policy.md)) |
| `profiling.py` | torch.profiler traces, overlap analysis | Overlap from kernel intervals in the trace, not inferred |
| `comm.py` | Collective bandwidth microbenchmark | nccl-tests busbw conventions |
| `slurm.py` | sbatch rendering, submit/status/cancel/logs/diagnose | One torchrun per node ([ADR 0004](decisions/0004-slurm-launch.md)) |
| `benchmark.py` | Suites of one-variable ablations | Each run is a fresh process; failures and OOMs are recorded, not dropped |
| `report.py` | Static report | Renders only from raw files; explicit pending state |

## Training step (one optimizer step)

```mermaid
sequenceDiagram
  participant S as TrainStream
  participant M as Model (DDP/FSDP)
  participant O as Optimizer
  loop grad_accum_steps micro-batches
    S->>M: (x, y) on device (prefetched on side stream)
    Note over M: non-final micro-step: DDP no_sync /<br/>FSDP set_requires_gradient_sync(False)
    M->>M: forward (autocast or FSDP param_dtype)
    M->>M: backward(loss / accum)<br/>final micro-step: grad all-reduce (DDP) or reduce-scatter (FSDP)
  end
  M->>O: unscale (fp16) -> clip_grad_norm -> step -> zero_grad -> LR schedule step
```

## Data loading and GPU execution

```mermaid
flowchart LR
  ds[(Dataset<br/>memmap uint16 / synthetic)] --> w[DataLoader workers<br/>num_workers, prefetch_factor]
  w --> pin[pinned host buffers<br/>pin_memory]
  pin -->|"non_blocking copy on side stream<br/>(cuda_prefetch)"| dev[device batch N+1]
  dev -->|"wait_stream + record_stream"| comp[compute on batch N]
```

## Metrics collection and reporting

```mermaid
flowchart LR
  loop[Trainer] -->|every log_interval: 1 sync| jl[metrics.jsonl<br/>train / eval / checkpoint / resume]
  loop -->|end of run| sm[summary.json<br/>medians over steady-state intervals]
  loop -->|profile=true| tr[traces/*.json.gz +<br/>profile_summary_rank*.json]
  cb[scalefront comm] --> cj[comm/*.json]
  sm --> agg[benchmark.aggregate<br/>suite_summary.json]
  agg --> rep[scalefront report<br/>PNG + index.html]
  cj --> rep
  jl --> rep
```

Detailed subsystem docs: [distributed-training.md](distributed-training.md),
[performance-engineering.md](performance-engineering.md), [checkpoint-recovery.md](checkpoint-recovery.md),
[benchmark-methodology.md](benchmark-methodology.md), [amarel-setup.md](amarel-setup.md).
