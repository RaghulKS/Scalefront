# Benchmark methodology

## Principles

1. **One variable at a time.** Each suite (`configs/experiments/*.yaml`) fixes a base config and changes
   one field per variant. Combinations are only measured after the isolated effects.
2. **Fresh process per measurement.** Every (variant, repeat) is its own process (torchrun for
   multi-GPU), so allocator caches, cuDNN autotuning and OOM state never leak between runs.
3. **Warmup excluded.** The first `warmup_log_intervals` log intervals (default 2 × 10 steps) are
   excluded from summary statistics. They contain allocator growth, kernel selection and `torch.compile`.
4. **Repeats and spread.** Key comparisons use 3 repeats. Reports show the median of per-run medians, with
   min/max whiskers and n. Variability across repeats on a shared cluster is part of the result.
5. **Failures are data.** OOM, timeout and crash are recorded per repeat (`statuses` in
   `suite_summary.json`) and shown in the report. No throughput is ever assigned to a failed run.
6. **Provenance.** Every `summary.json` records the git SHA (and dirty flag), hostname, SLURM job id and
   node list, GPU names, driver, CUDA runtime, NCCL and torch versions, and the full config. Raw
   `metrics.jsonl` files sit next to it.

## Timed regions and synchronization

- **Throughput** (`timing=basic`): for each log interval, `tokens = steps × global_batch_tokens` and
  `time = rank-0 wall clock between two synchronized points` (an all-reduce of the loss plus
  `cuda.synchronize`). This is global work over global elapsed time. Rank-local rates are never averaged.
  Eval and checkpoint pauses are excluded.
- **Step breakdown** (`timing=breakdown`): CUDA events around H2D, forward, backward and optimizer,
  with one event sync per step, plus host-side data-wait time. Reported separately because extra syncs
  reduce overlap (cost measured in the datapipe suite: `w4_pin` vs `w4_breakdown`).
- **Communication:** (a) `scalefront comm` microbenchmarks with warmup, 20 timed iterations, and the
  slowest rank's time; (b) profiler traces, from which NCCL kernel time and overlap with compute kernels
  are computed (`profiling.overlap_stats`); (c) scaling deltas (weak-scaling step time at N GPUs vs 1 GPU =
  exposed communication + imbalance).
- **Memory:** `torch.cuda.max_memory_allocated` (tensor memory) and `max_memory_reserved` (allocator
  footprint), the max over ranks, reset at the start of the run.
- **Utilization:** NVML GPU utilization is a coarse "kernel running" sampled fraction, not SM occupancy.
  **MFU is an estimate**: `tokens/s × (6N + 12·L·d·T) / (num_gpus × datasheet dense peak)` with N = non-
  embedding parameters including the LM head. Activation-checkpoint recompute is not credited (MFU, not
  HFU). Peaks: A100 312 TFLOP/s BF16 dense, 19.5 TFLOP/s strict FP32; L40S 362 TFLOP/s BF16 dense.

## Scaling definitions

- **Strong scaling:** fixed global batch (32 × 1024 tokens per optimizer step). Fewer accumulation steps at
  higher GPU counts. speedup(N) = throughput(N)/throughput(1); efficiency = speedup/N.
- **Weak scaling:** fixed per-GPU work (8 × 1024 tokens per GPU per step), so the global batch grows with
  N. efficiency = throughput(N)/(N × throughput(1)). Weak-scaling throughput gains are **not** a
  fixed-workload speedup, and larger global batches can change convergence per token.
- Baseline for both is the 1-GPU run of the same strategy, on the same node type, in the same suite.

## Convergence comparisons

Same model init (seed), data order (sampler seed), validation split (TinyStories official validation
file), global batch (64 × 512 tokens), optimizer and schedule, and token budget (2000 steps = 65.5M
tokens). Loss is reported against optimizer steps, tokens, and training wall-clock (excluding eval). The
time-to-target threshold (val loss 2.0) is fixed before running. If it is not reached, the result is
reported as "not reached".

## Known threats to validity

- Shared nodes: other tenants can contend for PCIe, CPU and memory bandwidth. Mitigated with whole-node or
  4-GPU allocations, `nvidia-smi` logging, and repeats. It cannot be eliminated.
- Synthetic data removes I/O variance but also removes tokenization cost. The datapipe suite's synthetic
  generator does real per-sample CPU work to emulate it.
- The models are small (77M-2.8B) relative to production. Communication/computation ratios at frontier
  scale differ (see [engineering-report.md](engineering-report.md), "scaling discussion").
