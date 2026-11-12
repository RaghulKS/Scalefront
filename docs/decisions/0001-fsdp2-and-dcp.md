# ADR 0001: FSDP2 (`fully_shard`) and Distributed Checkpoint, not FSDP1

**Status:** accepted (2026-12-06)

**Context.** The target environment (Amarel, driver 580) runs current PyTorch wheels (2.15). FSDP1
(`FullyShardedDataParallel`) flattens parameters into `FlatParameter`s, which complicates per-parameter
state, mixed precision and checkpointing. FSDP2 shards each parameter as a `DTensor` along dim 0.

**Decision.** Use FSDP2 `fully_shard` per Transformer block plus the root. Use DCP
(`torch.distributed.checkpoint` with `get_state_dict`/`set_state_dict`) for every strategy, including
single-process runs.

**Consequences.**
- One checkpoint code path; FQNs carry no wrapper prefixes, so an FSDP checkpoint resumes under DDP or a
  single process and the reverse (tested in `test_fsdp_checkpoint_resumes_under_ddp_and_single`).
- DCP reshards on load, so world size can change between save and resume (RNG streams are then not
  restored; documented in `docs/checkpoint-recovery.md`).
- Requires torch >= 2.6. FSDP1 environments are not supported. That is an explicit floor in
  `pyproject.toml`, not silent API mixing.
- FP16 + FSDP is rejected by config validation (no sharded grad scaler wired in); BF16 is the
  supported reduced precision under FSDP.
