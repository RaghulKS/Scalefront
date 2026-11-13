from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from scalefront.config import load_config

REPO = Path(__file__).resolve().parents[1]

# torchrun's TCPStore needs libuv, which Windows wheels lack -> multi-process tests run on Linux/WSL/CI.
CAN_TORCHRUN = sys.platform != "win32"


def tiny_cfg(tmp_path: Path, *overrides: str):
    base = [
        f"out_dir={tmp_path.as_posix()}",
        "max_steps=12",
        "log_interval=4",
        "eval_interval=0",
        "warmup_steps=2",
        "lr=3e-3",
        "micro_batch_size=4",
        "data.synthetic_train_samples=512",
    ]
    return load_config(None, base + list(overrides))


def run_single(cfg):
    from scalefront.distributed import init_distributed
    from scalefront.train import Trainer

    t = Trainer(cfg, init_distributed(cfg))  # resolves device (cuda/cpu) exactly like the CLI
    return t, t.run()


def torchrun(
    nproc: int, *args: str, env: dict | None = None, timeout: int = 300, extra: tuple[str, ...] = ()
) -> subprocess.CompletedProcess:
    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        f"--nproc_per_node={nproc}",
        *extra,
        "-m",
        "scalefront",
        *args,
    ]
    # Pin gloo to loopback: hosts whose hostname maps to 127.0.1.1 (Debian/WSL /etc/hosts) otherwise
    # fail to reconnect after a torchrun worker-group restart (see docs/debugging-log.md, case 1).
    base = {"OMP_NUM_THREADS": "1", "GLOO_SOCKET_IFNAME": os.environ.get("GLOO_SOCKET_IFNAME", "lo")}
    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout,
        cwd=REPO,
        env={**os.environ, **base, **(env or {})},
    )


def final_weights(ckpt_dir: Path, cfg) -> dict[str, torch.Tensor]:
    from scalefront.checkpoint import list_checkpoints, load_model_weights
    from scalefront.model import Transformer

    return load_model_weights(list_checkpoints(ckpt_dir)[-1], Transformer(cfg.model)).state_dict()


def assert_state_close(a: dict, b: dict, atol: float, rtol: float = 0.0) -> None:
    assert a.keys() == b.keys()
    for k in a:
        torch.testing.assert_close(a[k], b[k], atol=atol, rtol=rtol, msg=lambda m, k=k: f"{k}: {m}")


requires_torchrun = pytest.mark.skipif(not CAN_TORCHRUN, reason="torchrun TCPStore unsupported on Windows")
requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
requires_2gpu = pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs >= 2 GPUs")
