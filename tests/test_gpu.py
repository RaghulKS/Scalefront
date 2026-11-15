"""CUDA / NCCL tests. Skipped (never faked) without GPUs. Run on Amarel: scripts/slurm/gpu_tests.sbatch."""

import json

import pytest
import torch

from tests.conftest import (
    assert_state_close,
    final_weights,
    requires_2gpu,
    requires_cuda,
    run_single,
    tiny_cfg,
    torchrun,
)

pytestmark = [pytest.mark.gpu, requires_cuda]

GPU = [
    "device=cuda",
    "max_steps=16",
    "log_interval=4",
    "eval_interval=8",
    "lr=3e-3",
    "warmup_steps=2",
    "data.synthetic_train_samples=1024",
]


def test_cuda_forward_backward_bf16():
    from scalefront.config import ModelConfig
    from scalefront.model import Transformer

    m = Transformer(ModelConfig(vocab_size=128, seq_len=32, d_model=64, n_heads=4)).cuda()
    x = torch.randint(0, 128, (4, 32), device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits, loss = m(x, x)
    assert logits.dtype == torch.bfloat16 and loss.dtype == torch.float32
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())


def test_bf16_capability_reported():
    major, _ = torch.cuda.get_device_capability()
    assert torch.cuda.is_bf16_supported() == (major >= 8)


@pytest.mark.parametrize("precision", ["fp32", "bf16", "fp16"])
def test_single_gpu_training(tmp_path, precision):
    _, s = run_single(
        tiny_cfg(
            tmp_path,
            *GPU,
            f"precision={precision}",
            "data.num_workers=2",
            "data.pin_memory=true",
            "data.persistent_workers=true",
            "timing=breakdown",
        )
    )
    assert s["status"] == "ok" and s["device"].startswith("NVIDIA")
    losses = [
        json.loads(x)["loss"]
        for x in (tmp_path / "run" / "metrics.jsonl").read_text().splitlines()
        if json.loads(x)["kind"] == "train"
    ]
    assert losses[-1] < losses[0]
    assert s["peak_mem_allocated_gib"] > 0
    assert {"forward", "backward", "optimizer"} <= set(s["phases_s_per_step"])


def test_cuda_prefetch_matches_plain_loading(tmp_path):
    ov = [*GPU, "data.pin_memory=true", "eval_interval=0"]
    a, _ = run_single(tiny_cfg(tmp_path, *ov, "run_name=a"))
    b, _ = run_single(tiny_cfg(tmp_path, *ov, "run_name=b", "data.cuda_prefetch=true"))
    assert_state_close(a.model.state_dict(), b.model.state_dict(), atol=1e-4, rtol=1e-4)


def test_gpu_resume_matches_uninterrupted(tmp_path):
    ck = (tmp_path / "ck").as_posix()
    det = [*GPU, "eval_interval=0", "deterministic=true"]
    ref, _ = run_single(tiny_cfg(tmp_path, *det, "run_name=ref"))
    with pytest.raises(Exception, match="injected"):
        run_single(
            tiny_cfg(
                tmp_path,
                *det,
                "run_name=a",
                f"checkpoint.dir={ck}",
                "checkpoint.interval=8",
                "fail_at_step=10",
                "fail_mode=exception",
            )
        )
    res, _ = run_single(
        tiny_cfg(tmp_path, *det, "run_name=b", f"checkpoint.dir={ck}", "checkpoint.resume=auto")
    )
    assert_state_close(ref.model.state_dict(), res.model.state_dict(), atol=1e-5, rtol=1e-5)


def _launch(tmp, name, nproc, *ov, ok=True):
    args = ["train", "-c", "/dev/null"]
    for o in [*GPU, f"out_dir={tmp}", f"run_name={name}", f"checkpoint.dir={tmp / ('ck_' + name)}", *ov]:
        args += ["-s", o]
    r = torchrun(nproc, *args)
    if ok:
        assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return r


@requires_2gpu
@pytest.mark.multigpu
@pytest.mark.parametrize("strategy", ["ddp", "fsdp"])
def test_nccl_two_gpu_matches_single_gpu(tmp_path, strategy):
    cfg = tiny_cfg(
        tmp_path,
        *GPU,
        "micro_batch_size=8",
        "run_name=single",
        "eval_interval=0",
        f"checkpoint.dir={(tmp_path / 'ck_single').as_posix()}",
    )
    run_single(cfg)
    r = _launch(tmp_path, strategy, 2, f"strategy={strategy}", "micro_batch_size=4", "eval_interval=0")
    assert "backend=nccl" in r.stdout
    assert_state_close(
        final_weights(tmp_path / f"ck_{strategy}", cfg),
        final_weights(tmp_path / "ck_single", cfg),
        atol=1e-4,
        rtol=1e-4,
    )


@requires_2gpu
@pytest.mark.multigpu
@pytest.mark.parametrize("strategy", ["ddp", "fsdp"])
def test_nccl_bf16_training_and_crash_recovery(tmp_path, strategy):
    base = [f"strategy={strategy}", "precision=bf16", "micro_batch_size=4", "eval_interval=0"]
    _launch(tmp_path, "ref", 2, *base)
    r = _launch(
        tmp_path, "crash", 2, *base, "checkpoint.interval=6", "fail_at_step=9", "fail_rank=1", ok=False
    )
    assert r.returncode != 0 and "fault-injection" in r.stdout + r.stderr
    _launch(tmp_path, "crash", 2, *base, "checkpoint.resume=auto")
    cfg = tiny_cfg(tmp_path, *GPU)
    a, b = final_weights(tmp_path / "ck_crash", cfg), final_weights(tmp_path / "ck_ref", cfg)
    assert_state_close(a, b, atol=1e-3, rtol=1e-3)  # bf16 compute; NCCL reductions are run-to-run stable


@requires_2gpu
@pytest.mark.multigpu
def test_fsdp_reduces_per_gpu_memory(tmp_path):
    model = [
        "model.vocab_size=50304",
        "model.seq_len=256",
        "model.d_model=1024",
        "model.n_layers=8",
        "model.n_heads=16",
        "max_steps=4",
        "log_interval=2",
        "micro_batch_size=2",
        "checkpoint.save_final=false",
    ]
    peaks = {}
    for strategy in ("ddp", "fsdp"):
        _launch(tmp_path, strategy, 2, f"strategy={strategy}", *model)
        peaks[strategy] = json.loads((tmp_path / strategy / "summary.json").read_text())[
            "peak_mem_allocated_gib"
        ]
    assert peaks["fsdp"] < 0.8 * peaks["ddp"], peaks
