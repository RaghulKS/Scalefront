# Implementation plan

Order follows dependency and risk: correctness first, then hardware validation, then measurement.

1. [x] Scaffold, config schema + validation
2. [x] Model (RoPE, SDPA causal attention, SwiGLU, RMSNorm, GPT-2 init, param/FLOP accounting)
3. [x] Data: synthetic deterministic + uint16 token blocks; resumable world-size-invariant sampler;
       DataLoader workers/pinning/prefetch; CUDA side-stream prefetch
4. [x] Trainer: AdamW, warmup+cosine, clipping, accumulation, AMP (bf16/fp16+scaler), eval, JSONL metrics
5. [x] Distributed: PG lifecycle, DDP (bucket cap, no_sync), FSDP2 (per-block fully_shard, MP policy, prefetch)
6. [x] DCP checkpointing: atomic publish, manifest+sha256, retention, auto-discovery, fault injection
7. [x] CPU multi-process tests (gloo): equivalence, crash/resume, torchrun restart, resharding
8. [x] SLURM: sbatch templates (1 GPU, 1-node multi-GPU, multi-node, arrays), preflight, orchestration CLI
9. [x] NCCL comm microbenchmark (all-reduce / all-gather / reduce-scatter, busbw)
10. [x] Profiling mode (torch.profiler trace + NCCL kernel time + overlap from trace)
11. [x] Benchmark runner (one-variable ablations, repeats, aggregation) + suites A-H
12. [x] Dataset prep (TinyStories, GPT-2 BPE via tiktoken) for convergence experiments
13. [x] GPU validation on Amarel: tests/test_gpu.py (job 64909030), suites A-H, 1-2 nodes
14. [x] Report generator (matplotlib PNG + static HTML from raw results)
15. [x] CI (ruff, mypy, unit + gloo tests on ubuntu, gitleaks), docs, ADRs
