# Progress log

Status vocabulary: **HW** = hardware-validated (real GPU run, evidence linked), **CPU** = CPU-validated (tests),
**PENDING** = implemented, hardware validation pending, **BLOCKED**, **N/I** = not implemented.

## Environment (discovered 2026-12-06)
- Dev machine: Windows 11, Python 3.11, no local GPU. WSL2 Ubuntu used for Linux/torchrun tests.
- Torch 2.15.0 (CPU wheel locally). Windows wheels lack libuv, so torchrun's TCPStore fails there and
  multi-process tests run in WSL/CI.
- Amarel: account `general`, partition `gpu`. Nodes seen: 4x A100-PCIE-40GB (PCIe, no NVLink),
  4x L40S-48GB, 2x V100 (Volta). Driver 580.126.09 (CUDA 13.0). HDR/NDR InfiniBand.
  GPU nodes are shared with other users' jobs, so benchmarks request whole nodes (`--exclusive`).

## Capability status
| Capability | Status | Evidence |
|---|---|---|
| Decoder-only Transformer (RoPE, SDPA, SwiGLU, RMSNorm) | CPU | tests/test_model.py |
| Single-process training | CPU | tests/test_train.py |
| Gloo multi-process DDP / FSDP2 (2 and 4 ranks) | CPU | tests/test_distributed.py |
| DDP/FSDP vs single-process numerical equivalence | CPU | tests/test_distributed.py |
| Gradient accumulation (+ no_sync / FSDP sync suppression) | CPU | test_train.py, test_distributed.py |
| Activation checkpointing (grad equivalence) | CPU | test_model.py, test_train.py |
| DCP checkpoint/resume (bitwise on CPU), corruption/incomplete detection | CPU | test_train.py |
| Worker crash + resume; torchrun auto-restart + resume | CPU | test_distributed.py |
| Cross-strategy resharding (FSDP ckpt to DDP/single) | CPU | test_distributed.py |

## Debugging log (real issues found during development)
1. **torchrun restart: gloo `Connection refused` in the restarted worker group (misdiagnosed once).**
   After `--max-restarts` relaunched the group, one rank failed in `connectFullMesh` with `Connection
   refused` to its peer's advertised address. *First hypothesis (wrong):* the WSL hostname resolves to
   127.0.1.1, so I pinned `GLOO_SOCKET_IFNAME=lo`, and the local run then passed. *Disproved by CI:* GitHub's
   runner failed the same way on `127.0.0.1` with the pin in place. *Root cause:* torchrun's agent TCPStore
   outlives worker restarts, and torch 2.15 does not namespace worker keys per attempt for the agent store.
   A restarted rank can read the previous attempt's peer address (a dead process) before the new peer
   overwrites it. It is a race, which is why it looked environment-dependent. *Fix:* when
   `TORCHELASTIC_USE_AGENT_STORE=True`, `init_distributed` connects to the agent store and wraps it in
   `PrefixStore("scalefront/attempt_<TORCHELASTIC_RESTART_COUNT>")`. Verified 3/3 restarts without the
   interface pin (failed before), and the pin was removed. Regression test:
   `test_torchrun_restart_recovers_automatically`.
2. **Test bug: LR schedule mismatch in the resharding test.** The resharding test first compared a 6-step run's
   checkpoint against a 12-step reference. The cosine schedule depends on max_steps, so the trajectories
   legitimately differed. Fixed by taking the mid-run checkpoint from the same 12-step run.
3. **CI-only equivalence mismatch (tolerance, not a bug).** On GitHub's CPUs, 1 of 12,288 weights
   differed by 1.2e-5 against an atol of 1e-5 after 12 AdamW steps. Adam's update ~ lr*g/|g| amplifies
   reduction-order noise in near-zero gradient elements. Tolerance raised to 1e-4 (30x below lr). A
   wrong all-reduce produces errors of order lr across many elements.
4. **Single-GPU tests silently ran on CPU.** The test helper `run_single` built a default `DistEnv()`
   (CPU). On Amarel job 64908513, `cuda_prefetch` raised `Expected a cuda device, but got: cpu`, which
   exposed it. Results from those single-process tests were therefore not GPU evidence (the torchrun/NCCL
   tests were). Fix: resolve the device with `init_distributed`, and `Trainer` now rejects config/device
   mismatches. Regression test: `test_device_mismatch_rejected`.
5. **YAML 1.1 float parsing.** `lr=3e-3` parsed as a string (YAML 1.1 needs a dot). The config loader now
   coerces numeric strings for float fields.
6. **Validation loss was not comparable across GPU counts (found in real results).** In the TinyStories
   convergence suite, the 4-GPU runs ended with slightly *lower* training loss than the 1-GPU runs
   (1.4768 vs 1.4794) but slightly *higher* validation loss (1.4676 vs 1.4635), and they hit the target
   one eval later. Train and validation moving in opposite directions pointed at the measurement, not the
   training. *Cause:* each rank evaluated `eval_batches` micro-batches from its own shard, so the
   validation set grew with world size (640 sequences on 1 GPU, 2,560 on 4). *Fix:* the validation set is
   the first `eval_batches x micro_batch_size` sequences, split across ranks (unchanged for one process),
   and the 2-rank equivalence test now also compares validation loss with a single process. The 4-GPU
   convergence variants were re-run (job 64910563). The superseded runs are not kept as results.

## Next actions
See docs/implementation-plan.md.

## Commit SHA rewrite (2026-12-06)
History was rewritten once (author identity normalized, trailers removed; timestamps preserved), which changed every SHA. Runs that recorded the pre-rewrite source commit `0d4f3188324c83ebf9e6acf96a9c6d64d0141f9b` correspond to `f2a6bcdc22d4ba426e08d00fd65709e39b2483ec` (same tree). Earlier runs (precision, scaling_weak, gpu_tests) predate SHA recording and ran from the tree of `fix(tests): single-process GPU tests silently ran on CPU` plus later tracked edits synced mid-suite.
