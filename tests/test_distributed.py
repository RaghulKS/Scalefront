"""Real multi-process tests (torchrun + gloo on CPU). No mocked collectives.

Equivalence strategy: W ranks x micro-batch B see exactly the same global batch as one process with
micro-batch W*B (see data.py sharding invariant), so final weights must match within fp32 reduction-order
tolerance. atol=1e-4 (30x below lr=3e-3): Adam's update ~ lr*g/|g| amplifies reduction-order noise in
near-zero gradient elements (observed 1.2e-5 on one element on CI CPUs); a missing or wrong all-reduce
produces errors of order lr across many elements. If the sampler duplicated or dropped samples across
ranks, these comparisons would fail.
"""

import json
from pathlib import Path

import pytest

from tests.conftest import (
    assert_state_close,
    final_weights,
    requires_torchrun,
    run_single,
    tiny_cfg,
    torchrun,
)

pytestmark = [pytest.mark.distributed, requires_torchrun]

COMMON = [
    "max_steps=12",
    "log_interval=4",
    "eval_interval=0",
    "warmup_steps=2",
    "lr=3e-3",
    "data.synthetic_train_samples=512",
    "device=cpu",
]


def launch(tmp: Path, name: str, nproc: int, *ov: str, expect_ok: bool = True, extra=(), env=None):
    args = [
        "train",
        "-c",
        "/dev/null",
        *[
            a
            for o in COMMON
            + [f"out_dir={tmp}", f"run_name={name}", f"checkpoint.dir={tmp / ('ck_' + name)}", *ov]
            for a in ("-s", o)
        ],
    ]
    r = torchrun(nproc, *args, extra=extra, env=env)
    if expect_ok:
        assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return r


def single_ref(tmp: Path, micro: int, *ov: str):
    cfg = tiny_cfg(
        tmp,
        *COMMON,
        f"micro_batch_size={micro}",
        "run_name=single",
        f"checkpoint.dir={(tmp / 'ck_single').as_posix()}",
        *ov,
    )
    run_single(cfg)
    return cfg, final_weights(tmp / "ck_single", cfg)


def losses(tmp: Path, name: str, kind: str = "train", key: str = "loss") -> list[float]:
    rows = [json.loads(x) for x in (tmp / name / "metrics.jsonl").read_text().splitlines()]
    return [r[key] for r in rows if r["kind"] == kind]


@pytest.mark.parametrize("strategy", ["ddp", "fsdp"])
def test_two_rank_matches_single_process(tmp_path, strategy):
    cfg, ref = single_ref(tmp_path, 8, "eval_interval=6", "eval_batches=4")
    # same 32 validation sequences: 8 batches x 4 split over 2 ranks vs 4 batches x 8 in one process
    ov = (f"strategy={strategy}", "micro_batch_size=4", "eval_interval=6", "eval_batches=8")
    launch(tmp_path, strategy, 2, *ov)
    assert_state_close(final_weights(tmp_path / f"ck_{strategy}", cfg), ref, atol=1e-4)
    # globally aggregated (all-reduced) training loss equals the single-process loss on the same batch
    for a, b in zip(losses(tmp_path, strategy), losses(tmp_path, "single"), strict=True):
        assert a == pytest.approx(b, abs=1e-5)
    val, val_ref = (
        losses(tmp_path, strategy, "eval", "val_loss"),
        losses(tmp_path, "single", "eval", "val_loss"),
    )
    assert len(val) == 2 and val == pytest.approx(val_ref, abs=1e-4)


@pytest.mark.parametrize("strategy", ["ddp", "fsdp"])
def test_accumulation_with_sync_suppression(tmp_path, strategy):
    """no_sync (DDP) / set_requires_gradient_sync(False) (FSDP) on non-final micro-steps."""
    cfg, ref = single_ref(tmp_path, 8)
    launch(tmp_path, strategy, 2, f"strategy={strategy}", "micro_batch_size=2", "grad_accum_steps=2")
    assert_state_close(final_weights(tmp_path / f"ck_{strategy}", cfg), ref, atol=1e-4)


def test_four_ranks_fsdp(tmp_path):
    cfg, ref = single_ref(tmp_path, 8)
    launch(tmp_path, "fsdp4", 4, "strategy=fsdp", "micro_batch_size=2")
    assert_state_close(final_weights(tmp_path / "ck_fsdp4", cfg), ref, atol=1e-4)


def test_worker_crash_then_resume_matches_reference(tmp_path):
    launch(tmp_path, "ref", 2, "strategy=ddp", "micro_batch_size=4")
    r = launch(
        tmp_path,
        "crash",
        2,
        "strategy=ddp",
        "micro_batch_size=4",
        "checkpoint.interval=5",
        "fail_at_step=7",
        "fail_rank=1",
        "fail_mode=exit",
        expect_ok=False,
    )
    assert r.returncode != 0 and "fault-injection" in r.stdout + r.stderr
    # resume into the same checkpoint dir (written by the crashed run)
    launch(tmp_path, "crash", 2, "strategy=ddp", "micro_batch_size=4", "checkpoint.resume=auto")
    cfg = tiny_cfg(tmp_path, *COMMON)
    assert_state_close(
        final_weights(tmp_path / "ck_crash", cfg), final_weights(tmp_path / "ck_ref", cfg), atol=1e-6
    )


def test_torchrun_restart_recovers_automatically(tmp_path):
    """torchrun --max-restarts restarts the whole worker group; workers resume from the latest checkpoint.
    This is checkpoint-based restart, not live elastic recovery (in-flight progress since the last
    checkpoint is recomputed)."""
    launch(tmp_path, "ref", 2, "strategy=ddp", "micro_batch_size=4")
    r = launch(
        tmp_path,
        "auto",
        2,
        "strategy=ddp",
        "micro_batch_size=4",
        "checkpoint.interval=5",
        "checkpoint.resume=auto",
        "fail_at_step=7",
        "fail_rank=1",
        extra=("--max-restarts=1",),
    )
    out = r.stdout + r.stderr
    assert "fault-injection" in out and "[resume]" in out and "at step 5" in out
    cfg = tiny_cfg(tmp_path, *COMMON)
    assert_state_close(
        final_weights(tmp_path / "ck_auto", cfg), final_weights(tmp_path / "ck_ref", cfg), atol=1e-6
    )


def test_fsdp_checkpoint_resumes_under_ddp_and_single(tmp_path):
    """DCP checkpoints use parallelism-agnostic FQNs and reshard on load."""
    # uninterrupted 12-step FSDP run that also leaves a mid-run checkpoint at step 6
    launch(tmp_path, "src", 2, "strategy=fsdp", "micro_batch_size=4", "checkpoint.interval=6")
    src = tmp_path / "ck_src" / "step_00000006"
    launch(tmp_path, "to_ddp", 2, "strategy=ddp", "micro_batch_size=4", f"checkpoint.resume={src}")
    cfg = tiny_cfg(
        tmp_path,
        *COMMON,
        "micro_batch_size=8",
        "run_name=to_single",
        f"checkpoint.resume={src.as_posix()}",
        f"checkpoint.dir={(tmp_path / 'ck_single').as_posix()}",
    )
    run_single(cfg)
    ref = final_weights(tmp_path / "ck_src", cfg)
    assert_state_close(final_weights(tmp_path / "ck_to_ddp", cfg), ref, atol=1e-4)
    assert_state_close(final_weights(tmp_path / "ck_single", cfg), ref, atol=1e-4)


def test_strategy_single_rejects_multi_rank(tmp_path):
    r = launch(tmp_path, "bad", 2, "strategy=single", expect_ok=False)
    assert r.returncode != 0 and "use ddp or fsdp" in r.stdout + r.stderr
