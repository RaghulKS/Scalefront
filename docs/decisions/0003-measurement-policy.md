# ADR 0003: Measurement policy: two timing modes, global throughput from rank-0 wall time

**Status:** accepted

**Decision.**
- `timing=basic` (default, used for headline numbers): no extra syncs in the hot path. One
  synchronization per log interval; throughput = global tokens in interval / interval wall time. Ranks
  are lock-stepped by gradient collectives, so rank-0 wall time is global elapsed time. Rank-local
  throughputs are never averaged.
- `timing=breakdown`: CUDA events around H2D / forward / backward / optimizer, plus host-side data
  wait; one event sync per step. Used for attribution only, since it slightly perturbs overlap.
- `profile=true`: torch.profiler traces; comm/compute overlap computed from kernel intervals.
- MFU is labeled *estimated* (6N + 12LdT FLOPs/token against datasheet dense peak), never "measured".
- Eval and checkpoint time is excluded from throughput intervals and from `train_time_s`.
