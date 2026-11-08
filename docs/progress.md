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
1. **torchrun restart fails to reconnect under gloo in WSL.** After `--max-restarts` relaunched the worker
   group, rank 1 got `Connection refused` from rank 0's advertised address `127.0.1.1`. Root cause: the
   host's name resolves to 127.0.1.1 (Debian `/etc/hosts` convention), and gloo's interface auto-detection
   from the hostname is unreliable there. Fix: pin `GLOO_SOCKET_IFNAME=lo` in the test launcher, the same
   discipline as `NCCL_SOCKET_IFNAME` on clusters. Regression test: `test_torchrun_restart_recovers_automatically`.
2. **Test bug: LR schedule mismatch in the resharding test.** The resharding test first compared a 6-step run's
   checkpoint against a 12-step reference. The cosine schedule depends on max_steps, so the trajectories
   legitimately differed. Fixed by taking the mid-run checkpoint from the same 12-step run.
3. **YAML 1.1 float parsing.** `lr=3e-3` parsed as a string (YAML 1.1 needs a dot). The config loader now
   coerces numeric strings for float fields.

## Next actions
See docs/implementation-plan.md.
