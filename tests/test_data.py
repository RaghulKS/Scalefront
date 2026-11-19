import numpy as np
import pytest
import torch

from scalefront.config import load_config
from scalefront.data import ResumableDistributedSampler, SyntheticTokens, TokenBlocks, TrainStream


def test_synthetic_deterministic_and_learnable():
    a, b = SyntheticTokens(10, 8, 50, seed=3), SyntheticTokens(10, 8, 50, seed=3)
    assert torch.equal(a[4], b[4]) and a[4].shape == (9,)
    assert not torch.equal(a[4], SyntheticTokens(10, 8, 50, seed=4)[4])
    d = (a[4][1:] - a[4][:-1]) % 50
    assert len(set(d.tolist())) == 1  # constant stride -> predictable sequence


def test_token_blocks(tmp_path):
    toks = np.arange(1001, dtype=np.uint16)
    p = tmp_path / "train.bin"
    toks.tofile(p)
    ds = TokenBlocks(p, seq_len=100)
    assert len(ds) == 10
    assert ds[3].tolist() == list(range(300, 401))


@pytest.mark.parametrize("world", [1, 2, 3, 4])
def test_sampler_partition_disjoint_and_complete(world):
    n = 103
    shards = []
    for r in range(world):
        s = ResumableDistributedSampler(n, r, world, seed=0)
        s.set_epoch(5)
        shards.append(list(s))
    flat = [i for sh in shards for i in sh]
    assert len(flat) == len(set(flat)) == n - n % world  # no duplicates, only the tail dropped
    assert len({len(sh) for sh in shards}) == 1  # equal per-rank lengths (no collective mismatch)


def test_global_batches_independent_of_world_size():
    """Global micro-step j covers the same samples for W=1 (batch W*B) and W ranks (batch B)."""
    n, B = 64, 2
    single = list(ResumableDistributedSampler(n, 0, 1, seed=7))
    for W in (2, 4):
        per_rank = [list(ResumableDistributedSampler(n, r, W, seed=7)) for r in range(W)]
        for j in range(n // (W * B)):
            got = {i for r in range(W) for i in per_rank[r][j * B : (j + 1) * B]}
            assert got == set(single[j * W * B : (j + 1) * W * B])


def test_epochs_reshuffle():
    s = ResumableDistributedSampler(50, 0, 1, seed=0)
    e0 = list(s)
    s.set_epoch(1)
    assert sorted(e0) == sorted(s) and e0 != list(s)


def _stream(world=1, rank=0, **ov):
    cfg = load_config(
        None, ["micro_batch_size=3", "data.synthetic_train_samples=40"] + [f"{k}={v}" for k, v in ov.items()]
    )
    from scalefront.data import build_datasets

    return TrainStream(build_datasets(cfg)[0], cfg, rank, world, torch.device("cpu"))


def test_stream_resume_exact_across_epoch_boundary():
    ref = _stream()
    ref_batches = [next(ref)[0] for _ in range(30)]  # 13 batches/epoch -> crosses 2 epoch boundaries
    a = _stream()
    for _ in range(17):
        next(a)
    state = a.state_dict()
    assert state["epoch"] == 1
    b = _stream()
    b.load_state_dict(state)
    for i in range(17, 30):
        assert torch.equal(next(b)[0], ref_batches[i]), i


def test_stream_targets_are_shifted_inputs():
    x, y = next(_stream())
    assert torch.equal(x[:, 1:], y[:, :-1])


def test_sampler_start_realigned_after_world_size_change():
    """A position saved at W=2 (not a multiple of W=4) must still give equal per-rank lengths."""
    lens = []
    for r in range(4):
        s = ResumableDistributedSampler(100, r, 4, seed=0)
        s.set_epoch(0, start=6)
        lens.append(len(list(s)))
        assert len(list(s)) == len(s)
    assert len(set(lens)) == 1
