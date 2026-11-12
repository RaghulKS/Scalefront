# ADR 0002: World-size-invariant sampler instead of `DistributedSampler`

**Status:** accepted

**Context.** `torch.utils.data.DistributedSampler` pads with duplicated samples when the dataset size
is not divisible by world size, and resuming mid-epoch needs extra state. Equivalence tests also need
distributed and single-process runs to consume identical global batches.

**Decision.** `ResumableDistributedSampler`: one seeded permutation per epoch, truncated to a multiple
of W; rank r reads `perm[start + r :: W]`. Resume state = (epoch, global samples consumed).

**Consequences.** No duplicated samples (the < W tail is dropped, like `drop_last`). Global micro-step j
is the contiguous permutation slice `[jWB, (j+1)WB)` for any W, so DDP/FSDP runs can be compared against
single-process runs bit-for-bit up to reduction order. Resume is exact, including across epoch
boundaries and with CUDA-stream prefetch (positions travel with each batch).
