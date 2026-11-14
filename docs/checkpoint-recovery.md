# Checkpointing and recovery

## What is saved

| Item | Where | Notes |
|---|---|---|
| Model parameters | DCP shards (`__<rank>_0.distcp`, `.metadata`) | `get_state_dict` produces wrapper-free FQNs (no `module.` / FSDP prefixes) |
| Optimizer state (AdamW moments, step) | DCP shards | Sharded under FSDP; resharded on load |
| LR scheduler, grad scaler, global step, tokens seen, cumulative train time, time-to-target record | `trainer_state.pt` (rank 0) | |
| Data position | `trainer_state.pt` | `(epoch, global samples consumed)`; see [ADR 0002](decisions/0002-sampler-sharding.md) |
| Full config | `trainer_state.pt` | For provenance |
| RNG (python, numpy, torch CPU, CUDA) | `rng_rank<r>.pt` per rank | Restored only when the world size is unchanged |
| Integrity manifest | `manifest.json` | Sizes + sha256 of every file; written last |

## Publication protocol (crash consistency)

```mermaid
sequenceDiagram
  participant R0 as rank 0
  participant Rn as all ranks
  R0->>R0: rm -rf step_X.tmp; mkdir
  Rn->>Rn: barrier
  Rn->>Rn: dcp.save(model+optim) into step_X.tmp/<br/>torch.save(rng_rank r)
  R0->>R0: torch.save(trainer_state)
  Rn->>Rn: barrier
  Rn->>Rn: sha256 own files (parallel), all_gather_object
  R0->>R0: write manifest.json, os.replace(step_X.tmp, step_X)  (atomic)
  R0->>R0: retention: keep_last N, delete stale *.tmp
  Rn->>Rn: barrier
```

A crash at any point leaves either a complete `step_X/` with a manifest or a `step_X.tmp/` that
discovery ignores. `find_latest_valid` walks checkpoints newest-first and skips any whose manifest is
missing, unreadable, or whose files are missing or have the wrong size (sha256 is optional at discovery
because it reads every byte). An explicit `checkpoint.resume=<path>` validates with sha256
(`verify_checksums: true`) across ranks and fails loudly; it never loads a corrupted checkpoint.

## Guarantees and limits

- **Exact resume (same world size):** model, optimizer, scheduler, scaler, data position and RNG are
  restored. On CPU the resumed run is **bitwise identical** to an uninterrupted run
  (`test_resume_matches_uninterrupted`). On GPU with `deterministic=true` it matches within 1e-5
  (`test_gpu_resume_matches_uninterrupted`). GPU kernels are not guaranteed bitwise-deterministic.
- **Resharding resume (different strategy or world size):** model/optimizer/data position are exact;
  RNG streams are not restored (they are per-rank). With dropout = 0 (the default) this does not affect
  the trajectory beyond reduction-order effects (`test_fsdp_checkpoint_resumes_under_ddp_and_single`).
- **Lost progress** = steps since the last published checkpoint (bounded by `checkpoint.interval`).
- **This is checkpoint-based restart, not live elastic training.** When a rank dies, the job (or
  torchrun's worker group) stops; recovery restarts all workers and reloads. With
  `torchrun --max-restarts=N` plus `checkpoint.resume=auto`, restart is automatic
  (`test_torchrun_restart_recovers_automatically`). No in-memory state survives a failure, and a
  shrinking/growing world without restart is not implemented.
- Checkpoint I/O is synchronous (training pauses). Async DCP save is a natural next step for large models.

## Failure-injection scenarios (all automated)

| Scenario | Test |
|---|---|
| Stop at a known step, resume, compare with uninterrupted | `test_resume_matches_uninterrupted`, `test_gpu_resume_matches_uninterrupted` |
| Hard-kill one worker (`os._exit`) in a 2-rank job, resume | `test_worker_crash_then_resume_matches_reference`, `test_nccl_bf16_training_and_crash_recovery` |
| Incomplete checkpoint (no manifest, leftover `.tmp`) | `test_incomplete_checkpoint_skipped` |
| Corrupted shard (bit flip, same size) | `test_corrupted_checkpoint_detected` |
| Truncated shard | `test_truncated_checkpoint_detected` |
| Automatic restart by torchrun | `test_torchrun_restart_recovers_automatically` |

Fault injection is configured with `fail_at_step`, `fail_rank`, `fail_mode` (`exit` = hard crash with no
cleanup, `exception` = Python exception). It never re-fires in a resumed run or a torchrun restart.

Measured costs (write/read time, size, recovery latency, lost progress) on Amarel GPUs:
`benchmarks/results/recovery/` and [engineering-report.md](engineering-report.md).

## Security note

`trainer_state.pt` and `rng_rank*.pt` are loaded with `weights_only=False` because they contain
NumPy RNG state. Only load checkpoints you produced. DCP shards are tensor-only.
