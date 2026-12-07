# Limitations and non-goals

Stated plainly so that no result is read as more than it is.

## Scale actually tested

- Largest real execution: 2 nodes × 4 A100-PCIE-40GB (8 GPUs) on Rutgers Amarel, for DDP and FSDP2
  scaling runs of a 305M-parameter model, plus 4-GPU runs up to a 2.78B-parameter model (FSDP2). Nothing
  here is measured on hundreds or thousands of GPUs. The scaling discussion in
  `engineering-report.md` §7 is analysis, not evidence.
- The A100 nodes are **PCIe-only (no NVLink)**. Intra-node collectives are far slower than on SXM/NVLink
  systems, so communication overheads here are pessimistic relative to DGX-class hardware.
- Amarel GPU nodes are shared. All multi-GPU benchmark jobs requested whole nodes (`--exclusive`). The
  single-GPU suites (precision, memory, data pipeline, CPU baseline, 1-GPU convergence) shared their
  node with other tenants. Each benchmark job logs `nvidia-smi` at start
  ([slurm_logs](../benchmarks/results/slurm_logs/)). At the start of the precision (64909031) and data
  pipeline (64909174) jobs, the allocated GPU showed 22–26 GB in use at 100% utilization. This was
  transient: the FP32 precision run then allocated 21 GB of the 40 GB card without OOM, and BF16
  precision throughput (49,305 tok/s) matches the exclusive-node baseline in the optimizations suite
  (49,209) within 0.2%. The DDP diagnostic job held all 4
  GPUs but not the whole node.

## Functionality not implemented

- **No live elastic training.** Failures are handled by checkpoint-based restart (manual, or automatic
  via `torchrun --max-restarts`). Work since the last checkpoint is recomputed, and the world cannot
  shrink or grow without a restart.
- **No tensor, pipeline, sequence or context parallelism**, and no HSDP / 2-D meshes. Data parallelism
  only (DDP, FSDP2 full sharding).
- **No asynchronous checkpointing.** Saves are synchronous and pause training. Measured cost is in the
  recovery results.
- **FP16 + FSDP is rejected.** No sharded gradient scaler is wired in. BF16 is the reduced-precision path
  under FSDP.
- **No meta-device initialization.** FSDP materializes the full model on each GPU before sharding
  (`ponytail:` note in `distributed.py`). Fine up to the 2.78B `xl` preset on 40 GB GPUs; larger models need
  meta init + `to_empty`.
- **RNG is not restored across world-size changes** (per-rank streams). With dropout = 0 the default
  training trajectory is unaffected.
- **No custom kernels.** Attention is PyTorch SDPA (FlashAttention/memory-efficient backends).
- Windows: single-process training and all CPU tests run. Multi-process (torchrun) does not, because
  Windows torch wheels lack libuv for the TCPStore. Use WSL/Linux.

## Measurement caveats

- MFU is an **estimate** from analytic FLOPs and datasheet peaks. NVML GPU utilization is a coarse
  "kernel active" sample, not SM occupancy.
- Profiler overlap counts an NCCL kernel as busy for its whole duration, including time spent waiting for
  peers. Comm time is an upper bound on wire time.
- `timing=breakdown` adds one event sync per step and slightly changes overlap. Headline throughput uses
  `timing=basic`.
- Synthetic data is used for throughput suites (no I/O variance). Convergence uses TinyStories.
  TinyStories is simple, model-generated English, and good loss on it says little about general
  language-model quality.
- The DDP "zero overlap" finding is specific to the environment tested: PyTorch 2.15.0+cu132, NCCL
  2.30.7, A100 PCIe nodes whose GPUs talk through host shared memory. Its mechanism was not identified,
  and DDP-vs-FSDP conclusions may not transfer to NVLink systems.
- GPU training is not bitwise reproducible (atomics in attention and embedding backward, even with
  `deterministic=true`, which only warns). Recovery correctness on GPU is therefore judged against a
  measured run-to-run noise floor. On CPU it is bitwise.
- Recovery experiments checkpointed to node-local `/tmp`. Checkpoint cost on the shared GPFS filesystem
  was not measured.
- Convergence comparisons are single runs (one seed) per variant. Run-to-run variance in final loss
  was not measured with multiple seeds.

## Data and licensing

- TinyStories: CDLA-Sharing-1.0 (Eldan & Li, 2023). TinyShakespeare: public-domain text. Neither dataset
  is redistributed in this repository. `scalefront prepare-data` downloads them from the original sources.
