"""Single-process integration tests: convergence, accumulation equivalence, checkpoint recovery."""

import json
import shutil

import pytest
import torch

from scalefront import checkpoint as ckpt
from tests.conftest import assert_state_close, run_single, tiny_cfg


def weights(trainer):
    return {k: v.detach().clone() for k, v in trainer.model.state_dict().items()}


def test_loss_decreases_and_artifacts(tmp_path):
    cfg = tiny_cfg(tmp_path, "max_steps=60", "eval_interval=30", "micro_batch_size=8", "run_name=conv")
    _, s = run_single(cfg)
    lines = [json.loads(x) for x in (tmp_path / "conv" / "metrics.jsonl").read_text().splitlines()]
    losses = [r["loss"] for r in lines if r["kind"] == "train"]
    assert losses[-1] < losses[0] - 0.5
    assert s["status"] == "ok" and s["steps"] == 60 and s["final_val_loss"] is not None
    assert {"run_start", "train", "eval", "run_end"} <= {r["kind"] for r in lines}
    assert (tmp_path / "conv" / "summary.json").exists()


def test_grad_accumulation_equals_large_batch(tmp_path):
    """accum=4 x micro=2 must produce the same updates as accum=1 x micro=8 (same samples/step)."""
    a, _ = run_single(tiny_cfg(tmp_path, "run_name=a", "micro_batch_size=2", "grad_accum_steps=4"))
    b, _ = run_single(tiny_cfg(tmp_path, "run_name=b", "micro_batch_size=8", "grad_accum_steps=1"))
    assert_state_close(weights(a), weights(b), atol=2e-5)


def test_activation_checkpointing_training_equivalent(tmp_path):
    a, _ = run_single(tiny_cfg(tmp_path, "run_name=a"))
    b, _ = run_single(tiny_cfg(tmp_path, "run_name=b", "activation_checkpointing=true"))
    assert_state_close(weights(a), weights(b), atol=1e-5)


@pytest.mark.parametrize("precision", ["bf16", "fp16"])
def test_mixed_precision_cpu_runs(tmp_path, precision):
    _, s = run_single(tiny_cfg(tmp_path, f"precision={precision}", "max_steps=8"))
    assert s["precision"] == precision and s["final_train_loss"] < 7.0


def test_resume_matches_uninterrupted(tmp_path):
    ref, _ = run_single(tiny_cfg(tmp_path, "run_name=ref", "max_steps=20"))
    ck = tmp_path / "ck"
    # Run 1 crashes after step 13; the last checkpoint is step 10 -> 3 steps of lost progress.
    with pytest.raises(Exception, match="injected failure"):
        run_single(
            tiny_cfg(
                tmp_path,
                "run_name=r1",
                "max_steps=20",
                f"checkpoint.dir={ck.as_posix()}",
                "checkpoint.interval=10",
                "fail_at_step=13",
                "fail_mode=exception",
            )
        )
    assert [ckpt.step_of(p) for p in ckpt.list_checkpoints(ck)] == [10]
    resumed, s = run_single(
        tiny_cfg(
            tmp_path,
            "run_name=r2",
            "max_steps=20",
            f"checkpoint.dir={ck.as_posix()}",
            "checkpoint.resume=auto",
            "checkpoint.save_final=false",
        )
    )
    assert s["resumed_from"].endswith("step_00000010") and resumed.step == 20
    assert_state_close(weights(ref), weights(resumed), atol=0, rtol=0)  # bitwise on CPU
    assert resumed.tokens_seen == ref.tokens_seen


def _make_ckpts(tmp_path, steps=12, interval=4, keep=10):
    ck = tmp_path / "ck"
    run_single(
        tiny_cfg(
            tmp_path,
            f"max_steps={steps}",
            f"checkpoint.dir={ck.as_posix()}",
            f"checkpoint.interval={interval}",
            f"checkpoint.keep_last={keep}",
        )
    )
    return ck


def test_retention_and_manifest(tmp_path):
    ck = _make_ckpts(tmp_path, steps=20, interval=4, keep=2)
    steps = [ckpt.step_of(p) for p in ckpt.list_checkpoints(ck)]
    assert steps == [16, 20]
    man = json.loads((ck / "step_00000020" / "manifest.json").read_text())
    assert man["step"] == 20 and all(f["sha256"] for f in man["files"].values())


def test_incomplete_checkpoint_skipped(tmp_path):
    ck = _make_ckpts(tmp_path)
    latest = ckpt.list_checkpoints(ck)[-1]
    (latest / "manifest.json").unlink()  # simulate crash before publication marker
    shutil.copytree(latest, ck / "step_00000099.tmp")  # leftover partial write
    found = ckpt.find_latest_valid(ck, log=lambda m: None)
    assert found is not None and ckpt.step_of(found) == 8
    with pytest.raises(ckpt.CheckpointError, match="incomplete"):
        ckpt.validate(latest, checksums=True)


def test_corrupted_checkpoint_detected(tmp_path):
    ck = _make_ckpts(tmp_path)
    latest = ckpt.list_checkpoints(ck)[-1]
    shard = next(latest.glob("*.distcp"))
    data = bytearray(shard.read_bytes())
    data[len(data) // 2] ^= 0xFF  # flip one byte, same size
    shard.write_bytes(bytes(data))
    ckpt.validate(latest, checksums=False)  # size-only check cannot see it...
    with pytest.raises(ckpt.CheckpointError, match="sha256"):
        ckpt.validate(latest, checksums=True)  # ...the checksum does
    # explicit resume from the corrupted checkpoint fails loudly instead of loading garbage
    with pytest.raises(ckpt.CheckpointError):
        run_single(tiny_cfg(tmp_path, "run_name=bad", f"checkpoint.resume={latest.as_posix()}"))


def test_truncated_checkpoint_detected(tmp_path):
    ck = _make_ckpts(tmp_path)
    latest = ckpt.list_checkpoints(ck)[-1]
    shard = next(latest.glob("*.distcp"))
    shard.write_bytes(shard.read_bytes()[:100])
    found = ckpt.find_latest_valid(ck, log=lambda m: None)
    assert ckpt.step_of(found) == 8


def test_weights_only_loader_roundtrip(tmp_path):
    ck = _make_ckpts(tmp_path)
    from scalefront.model import Transformer

    cfg = tiny_cfg(tmp_path)
    m = ckpt.load_model_weights(ckpt.list_checkpoints(ck)[-1], Transformer(cfg.model))
    _, loss = m(torch.zeros(1, 8, dtype=torch.long), torch.zeros(1, 8, dtype=torch.long))
    assert torch.isfinite(loss)


def test_device_mismatch_rejected(tmp_path):
    """Regression: a CUDA config must never silently run on CPU (an early GPU test helper did)."""
    from scalefront.config import ConfigError
    from scalefront.distributed import DistEnv
    from scalefront.train import Trainer

    with pytest.raises(ConfigError, match="device=cuda"):
        Trainer(tiny_cfg(tmp_path, "device=cuda"), DistEnv())
