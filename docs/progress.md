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
| Decoder-only Transformer (RoPE, SDPA, SwiGLU, RMSNorm) | HW | test_model.py; all GPU suites |
| Single-GPU training, FP32 / BF16 / FP16 (+GradScaler) | HW | [precision](../benchmarks/results/precision/), [gpu_tests](../benchmarks/results/gpu_tests/) (job 64909030, 12/12) |
| DDP over NCCL, 2 and 4 GPUs (one node) | HW | test_gpu.py 2-GPU equivalence; [scaling_weak](../benchmarks/results/scaling_weak/), [scaling_strong](../benchmarks/results/scaling_strong/) |
| FSDP2 over NCCL, 2-8 GPUs; up to 2.78B params on 4 GPUs | HW | [scaling_weak_fsdp](../benchmarks/results/scaling_weak_fsdp/), [ddp_vs_fsdp](../benchmarks/results/ddp_vs_fsdp/) |
| Multi-node (2 × 4 GPUs) DDP / FSDP2 via SLURM | HW | [scaling_weak](../benchmarks/results/scaling_weak/), [scaling_weak_fsdp](../benchmarks/results/scaling_weak_fsdp/), [scaling_strong](../benchmarks/results/scaling_strong/), [comm (2 nodes)](../benchmarks/results/comm/a100_2node_8gpu.json) |
| Gloo multi-process DDP / FSDP2 (2 and 4 ranks) | CPU | test_distributed.py (CI) |
| DDP/FSDP vs single-process numerical equivalence | CPU + HW (2 GPUs) | test_distributed.py, test_gpu.py |
| Gradient accumulation (+ `no_sync` / FSDP sync suppression) | HW | [memory](../benchmarks/results/memory/), [comm_volume](../benchmarks/results/comm_volume/) |
| Activation checkpointing | HW | [memory](../benchmarks/results/memory/), [convergence](../benchmarks/results/convergence/) |
| BF16 gradient all-reduce (DDP comm hook) | HW | [comm_volume](../benchmarks/results/comm_volume/), [convergence](../benchmarks/results/convergence/) |
| `torch.compile` (per block) | HW | [optimizations](../benchmarks/results/optimizations/) |
| Data pipeline: workers, pinning, CUDA side-stream prefetch | HW | [datapipe](../benchmarks/results/datapipe/), test_gpu.py |
| DCP checkpoint/resume; corruption and incomplete-checkpoint detection | CPU (bitwise) + HW | test_train.py, test_gpu.py, [recovery](../benchmarks/results/recovery/) |
| Worker crash → resume; torchrun auto-restart → resume | CPU + HW (4 GPUs) | test_distributed.py, [recovery](../benchmarks/results/recovery/) |
| Cross-strategy resharding (FSDP checkpoint → DDP / single) | CPU | test_distributed.py |
| Profiling: trace, NCCL kernel time, comm/compute overlap | HW | [profile](../benchmarks/results/profile/) |
| NCCL collective bandwidth benchmark | HW (1 and 2 nodes) | [comm](../benchmarks/results/comm/) |
| Convergence on real text (TinyStories) across precision/strategy | HW | [convergence](../benchmarks/results/convergence/) |
| SLURM orchestration: render/submit/status/logs/diagnose | HW (Amarel) | all jobs above; test_tooling.py |
| Tensor / pipeline / sequence parallelism, HSDP | N/I | [limitations](limitations.md) |
| Asynchronous checkpointing, meta-device init | N/I | [limitations](limitations.md) |

Source provenance: each run records `git_sha` (`<sha> clean|dirty` of the synced tree) in `summary.json`.
The 4-GPU convergence variants ran from three consecutive commits (recorded as fe5b20d, 8fc7865, 2d720ed;
see the mapping below) because code was synced while the job ran. Those commits differ only in
`report.py` and scripts, not in any training code.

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

## Commit SHA mapping (history rewrites)
The history was rewritten twice before publication. The first rewrite (2026-12-06) normalized author
identity and removed trailers. The second (2026-12-07) folded small result/doc commits into their
neighbours (each squashed commit carries the timestamp of its last original commit) and replaced the
cluster username in `CLAUDE.md` with `$USER`. A later rewrite assigned approximate milestone dates from
November 1 through December 7, 2026 as a retrospective schedule.
The original Git commit dates span December 6 and 7. Runs record the
source commit in `summary.json` (`meta.git_sha`). Those SHAs map to the published history as
follows. The trees are identical except for that one redacted line in `CLAUDE.md`.

| recorded in results | published commit | runs |
|---|---|---|
| `0d4f318` | `21eb76caf0fb` | precision (bf16, fp16), baseline_cpu, memory and datapipe (first variants), 1-GPU fp32 convergence |
| `b8a4188` | `fde5142fddc2` | memory and datapipe (remaining variants) |
| `013f7e7` | `96416e711234` | 1-GPU bf16 convergence, single-node scaling_weak / scaling_strong / scaling_weak_fsdp |
| `206ee69` | `6b9c0465441d` | ddp_vs_fsdp, optimizations, single-node comm |
| `fe5b20d` | `80ac65071f93` | 4-GPU DDP convergence, DDP and FSDP2 profiles |
| `8fc7865` | `b4dc8b1f2c52` | 4-GPU FSDP2 convergence, CPU recovery dry run |
| `2d720ed` | `ee2c8293753b` | 4-GPU bf16-comm convergence, comm_volume, recovery, DDP diagnostics, all 2-node runs |

Runs with `git_sha: null` (5 precision runs, 1 baseline_cpu run) predate commit recording.
