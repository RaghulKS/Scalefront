# Distributed training

## Execution modes

| Mode | Launch | Backend | Status |
|---|---|---|---|
| Single process, CPU | `scalefront train -c configs/training/cpu_smoke.yaml` | none | CPU-validated |
| Single GPU | `scalefront train -c configs/training/single_gpu.yaml` | none | see [progress.md](progress.md) |
| Multi-process CPU (DDP / FSDP2) | `torchrun --standalone --nproc_per_node=2 -m scalefront train ... -s strategy=ddp -s device=cpu` | gloo | CPU-validated (2 and 4 ranks) |
| Multi-GPU DDP / FSDP2 | `torchrun --standalone --nproc_per_node=4 -m scalefront train -c configs/training/ddp.yaml` | NCCL | see progress.md |
| Multi-node | `sbatch --nodes=2 --gres=gpu:4 scripts/slurm/torchrun.sbatch train -c ...` | NCCL | see progress.md |

Process-group lifecycle (`distributed.py`): rank / local rank / world size come from torchrun's
environment; `torch.cuda.set_device(local_rank)` happens before `init_process_group`; NCCL groups are
created eagerly with `device_id` (communicator bound to the GPU and errors surface at init); the timeout is
`dist_timeout_s`; `destroy_process_group` runs in a `finally`. The backend is `nccl` on CUDA and `gloo` on
CPU. Requesting NCCL without CUDA is a configuration error. Nothing ever substitutes gloo for NCCL.

## DDP

```mermaid
flowchart LR
  subgraph r0[rank 0]
    f0[forward] --> b0[backward] --> g0[grad buckets]
  end
  subgraph r1[rank 1]
    f1[forward] --> b1[backward] --> g1[grad buckets]
  end
  g0 <-->|"NCCL all-reduce per bucket<br/>(overlaps with remaining backward)"| g1
  g0 --> o0[identical AdamW step]
  g1 --> o1[identical AdamW step]
```

- `DistributedDataParallel(model, device_ids=[local_rank], bucket_cap_mb=ddp_bucket_cap_mb,
  gradient_as_bucket_view=True)`. Parameters are broadcast from rank 0 at construction; we also seed every
  rank identically, so initialization is identical anyway.
- Gradient accumulation: `model.no_sync()` on non-final micro-steps (`ddp_no_sync_accum`) skips the
  all-reduce, so communication is paid once per optimizer step. The loss is divided by
  `grad_accum_steps`; with equal-length blocks this is exactly the global mean.
- Effective global batch = `micro_batch_size × grad_accum_steps × world_size` sequences
  (`config.effective_batch`), logged with every run.
- Metrics: training loss is all-reduced (mean over ranks of per-rank means; equal batch sizes make this
  the global mean). Validation loss likewise. Per-rank data-wait/compute/peak-memory are all-gathered at
  log intervals for imbalance reporting.
- Only rank 0 writes logs, summaries and the checkpoint manifest. DCP writes shards from every rank.

## FSDP2

```mermaid
flowchart TB
  subgraph fwd[forward of block i]
    ag["all-gather block i params (bf16)<br/>prefetch block i+1"] --> c[compute] --> rs1[reshard: free unsharded params]
  end
  subgraph bwd[backward of block i]
    ag2[all-gather block i params] --> c2[grad compute] --> rsg["reduce-scatter grads (fp32)<br/>each rank keeps its 1/W shard"]
  end
  fwd --> bwd --> opt["AdamW on local shards only<br/>(params, grads, moments all 1/W)"]
```

- `fully_shard(block, mesh, mp_policy, reshard_after_forward)` per Transformer block, then on the root
  (embedding, final norm, LM head). Each parameter becomes a `DTensor` sharded on dim 0, so parameters,
  gradients and optimizer state are all 1/W per rank (ZeRO-3 equivalent).
- Mixed precision: `MixedPrecisionPolicy(param_dtype=bf16, reduce_dtype=fp32)`. Compute and all-gathers run
  in BF16, gradient reduce-scatter runs in FP32, and the sharded master weights stay FP32. Autocast is
  not used under FSDP.
- **"bf16" is not the same recipe under DDP and FSDP.** DDP/single use autocast: parameters and the
  residual stream stay FP32 and only matmul/attention inputs are cast. FSDP's `param_dtype=bf16` casts the
  parameters themselves, so the embedding output, the residual stream and RMSNorm weights are BF16.
  DDP-vs-FSDP comparisons (throughput, memory, convergence) therefore include this precision difference.
  It is reported alongside every such result, not hidden.
- The last block is not resharded after forward (its parameters are needed immediately by backward).
  `fsdp_reshard_after_forward=false` keeps all parameters unsharded between forward and backward
  (ZeRO-2-like: less communication, more memory).
- Prefetch: FSDP2 implicitly overlaps the next block's all-gather. `fsdp_explicit_prefetch=N` sets
  explicit forward/backward prefetch of N blocks.
- Accumulation: `set_requires_gradient_sync(False)` on non-final micro-steps keeps unsharded gradients
  locally (no reduce-scatter). `fsdp_sync_grads_during_accum=true` reduce-scatters every micro-step,
  trading communication for memory.
- Gradient clipping uses `clip_grad_norm_` on DTensors. The returned norm is a DTensor and is
  materialized with `full_tensor()`.
- FP16 is rejected under FSDP (no sharded grad scaler wired in). Use BF16.

## Correctness evidence

The data sampler makes W ranks with micro-batch B consume exactly the samples a single process consumes
with micro-batch W·B. Therefore final weights must agree up to floating-point reduction order:

| Test | Compares | Tolerance |
|---|---|---|
| `test_two_rank_matches_single_process[ddp/fsdp]` | 2-rank gloo vs 1 process, weights + logged loss | 1e-4 |
| `test_accumulation_with_sync_suppression[ddp/fsdp]` | 2 ranks × 2 accum (sync suppressed) vs 1 process | 1e-4 |
| `test_four_ranks_fsdp` | 4-rank FSDP vs 1 process | 1e-4 |
| `test_grad_accumulation_equals_large_batch` | accum 4 × 2 vs 1 × 8 | 1e-4 |
| `test_fsdp_checkpoint_resumes_under_ddp_and_single` | FSDP checkpoint resumed as DDP and single | 1e-4 |
| `test_worker_crash_then_resume_matches_reference` | crash at step k + resume vs uninterrupted | 1e-6 |
| `test_nccl_two_gpu_matches_single_gpu[ddp/fsdp]` | 2 GPUs NCCL vs 1 GPU (A100) | 1e-4 |

Weights are compared after 12 AdamW steps at lr 3e-3. The 1e-4 tolerance is 30× below one step's update
size: Adam normalizes each update by the gradient's running RMS, so reduction-order noise in near-zero
gradient elements is amplified ([debugging log, case 3](progress.md#debugging-log-real-issues-found-during-development)).
A wrong or missing all-reduce produces lr-sized errors across many elements.

If the sampler duplicated or skipped samples across ranks, or gradient synchronization were wrong (e.g.
a missing all-reduce under `no_sync`), these comparisons would fail.

## Multi-node launch (SLURM)

```mermaid
flowchart LR
  sb[sbatch --nodes=2<br/>--ntasks-per-node=1 --gres=gpu:4] --> s0[srun task on node A]
  sb --> s1[srun task on node B]
  s0 --> t0["torchrun --nnodes=2 --nproc_per_node=4<br/>rdzv c10d @ nodeA:port"]
  s1 --> t1["torchrun --nnodes=2 --nproc_per_node=4<br/>rdzv c10d @ nodeA:port"]
  t0 --> w0[ranks 0-3]
  t1 --> w1[ranks 4-7]
  w0 <-->|NCCL over InfiniBand| w1
```

`MASTER_ADDR` is the first host of `$SLURM_JOB_NODELIST`. The port is derived from the job id (unique per
job), and `--rdzv_id=$SLURM_JOB_ID`. One torchrun per node means world size = nodes × GPUs per node,
never duplicated ([ADR 0004](decisions/0004-slurm-launch.md)).

## Failure behavior

- A rank that crashes makes torchrun terminate the remaining workers of the group (SIGTERM), and the job
  exits non-zero (`test_worker_crash_then_resume_matches_reference`). With `--max-restarts`, torchrun
  restarts the whole group and workers resume from the latest checkpoint.
- A rank that hangs makes peers block in the next collective until `dist_timeout_s`, after which the
  NCCL watchdog aborts. `scalefront slurm diagnose` recognizes these log signatures.
- On multi-homed hosts, pin socket interfaces with `GLOO_SOCKET_IFNAME` / `NCCL_SOCKET_IFNAME`. Note that a
  `Connection refused` after a torchrun restart was *not* an interface problem here, even though pinning
  appeared to fix it once ([debugging log, case 1](progress.md#debugging-log-real-issues-found-during-development)).
