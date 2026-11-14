# Performance engineering

Each optimization is an independent config switch, measured in isolation first (one-variable suites in
`configs/experiments/`). Measured outcomes are in [engineering-report.md](engineering-report.md) and
`benchmarks/results/`. This page explains the mechanisms.

## Mixed precision (`precision: fp32 | bf16 | fp16`)

- **Bottleneck:** FP32 matmuls run on CUDA cores (A100: 19.5 TFLOP/s) instead of tensor cores (312 TFLOP/s
  BF16), and FP32 activations double memory traffic and footprint.
- **Mechanism:** single/DDP use `torch.autocast(dtype)`: matmuls and attention run in BF16/FP16 while
  reductions, softmax statistics, RMSNorm (explicitly upcast in `RMSNorm.forward`) and the loss (logits cast
  to FP32 before cross-entropy) stay FP32. Master weights and AdamW states remain FP32. FSDP uses
  `MixedPrecisionPolicy(param_dtype=bf16, reduce_dtype=fp32)`, which casts the all-gathered parameters
  instead of autocasting.
- **FP16** has 5 exponent bits, so small gradients underflow. `torch.amp.GradScaler` scales the loss,
  unscales before clipping, and skips steps with inf/NaN. BF16 has FP32's exponent range and needs no scaler.
- **Hardware check:** BF16 requires compute capability >= 8.0. Requesting BF16 on a GPU without it is a
  configuration error, not a silent FP32 fallback (`_check_precision`). The precision actually used is
  logged in every run record.
- **Strict FP32 baseline:** TF32 matmul is left at PyTorch's default (off), so "fp32" really is FP32.
- **Stability check:** non-finite loss aborts the run with the step number. Grad norms are logged per interval.

## Gradient accumulation (`grad_accum_steps`)

- **Bottleneck:** activation memory limits the micro-batch, and communication per optimizer step is fixed
  cost.
- **Mechanism:** `accum` forward/backward passes, each with loss divided by `accum`, then one optimizer
  step. Equal-length blocks make this exactly the mean over the global batch
  (`test_grad_accumulation_equals_large_batch`). Partial windows cannot occur: the loop counts optimizer
  steps and the data stream rolls over epochs, so every step gets exactly `accum` micro-batches.
- **Distributed:** DDP `no_sync()` / FSDP `set_requires_gradient_sync(False)` skip gradient communication
  on non-final micro-steps. Global batch = micro × accum × world (logged).
- **Cost:** no extra FLOPs. Smaller micro-batches have lower GPU efficiency per kernel.

## Activation checkpointing (`activation_checkpointing`)

- **Bottleneck:** activations dominate memory at long sequence lengths and large micro-batches.
- **Mechanism:** per Transformer block, only the block input is saved. Backward recomputes the block's
  forward (`torch.utils.checkpoint`, non-reentrant). Granularity = one block, which balances memory saved
  against recompute and works with FSDP's per-block units.
- **Cost:** about one extra forward per block (~+33% FLOPs in theory). Correctness: gradients equal
  within 1e-6 (`test_activation_checkpointing_same_grads`).

## Input pipeline (`data.*`)

- `num_workers`, `prefetch_factor`, `persistent_workers`: overlap sample preparation with compute in
  worker processes.
- `pin_memory`: page-locked host buffers enable DMA and asynchronous copies.
- `non_blocking`: the H2D copy returns immediately (only truly async from pinned memory).
- `cuda_prefetch`: `TrainStream` issues batch N+1's H2D copy on a side CUDA stream, the compute stream
  waits on it, and `record_stream` prevents the allocator from reusing the buffer early. Positions travel
  with batches, so prefetching never breaks exact resume.
- **Attribution:** `timing=breakdown` reports host data-wait separately from H2D, forward, backward and
  optimizer. If data wait is approximately 0 with workers, the job is compute-bound.

## Other switches

- `compile`: `nn.Module.compile()` per block (in place, so checkpoint FQNs are unchanged).
- `optimizer_impl`: fused (single kernel over all params), foreach (multi-tensor kernels), or per-param loop.
- `ddp_bucket_cap_mb`: smaller buckets start all-reduce earlier during backward (better overlap, more
  launches); larger buckets mean fewer, larger messages (better bandwidth).
- `fsdp_reshard_after_forward`, `fsdp_explicit_prefetch`, `fsdp_sync_grads_during_accum`: FSDP memory vs
  communication trade-offs (see [distributed-training.md](distributed-training.md)).
- Attention always uses `F.scaled_dot_product_attention(is_causal=True)`, which dispatches to
  FlashAttention-2 / memory-efficient kernels on A100/L40S. That is library code, not ours.
