"""Checkpointing with PyTorch Distributed Checkpoint (DCP), atomic publication, and integrity checks.

Layout of one checkpoint (directory `step_00000120/`):
    .metadata, __<rank>_0.distcp   DCP shards: model + optimizer state (parallelism-agnostic FQNs, so a
                                   checkpoint written under FSDP can be loaded by DDP/single and vice versa)
    trainer_state.pt               rank 0: step, scheduler, grad scaler, data-stream position, config
    rng_rank<r>.pt                 per-rank RNG states (python, numpy, torch CPU/CUDA)
    manifest.json                  written LAST: file sizes + sha256; its presence marks completeness

Publication protocol: every rank writes into `step_X.tmp/`; after a barrier rank 0 writes the manifest
and atomically renames the directory to `step_X/`. A crash at any point leaves either a complete,
verifiable checkpoint or a `.tmp` directory that discovery ignores.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch import nn
from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict

from scalefront.distributed import DistEnv, all_reduce, barrier

MANIFEST = "manifest.json"
PREFIX = "step_"


class CheckpointError(RuntimeError):
    pass


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _gather_dicts(local: dict[str, Any], env: DistEnv) -> dict[str, Any]:
    if not env.is_distributed:
        return local
    out: list[Any] = [None] * env.world_size
    dist.all_gather_object(out, local)
    merged: dict[str, Any] = {}
    for d in out:
        merged.update(d)
    return merged


def rng_state() -> dict[str, Any]:
    s = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        s["cuda"] = torch.cuda.get_rng_state()
    return s


def set_rng_state(s: dict[str, Any]) -> None:
    random.setstate(s["python"])
    np.random.set_state(s["numpy"])
    torch.set_rng_state(s["torch"])
    if "cuda" in s and torch.cuda.is_available():
        torch.cuda.set_rng_state(s["cuda"])


def step_of(path: Path) -> int:
    return int(path.name[len(PREFIX) :].split(".")[0])


def save(
    ckpt_dir: str | Path,
    step: int,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    trainer_state: dict[str, Any],
    env: DistEnv,
    checksums: bool = True,
    keep_last: int = 0,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    root = Path(ckpt_dir)
    final = root / f"{PREFIX}{step:08d}"
    tmp = root / f"{final.name}.tmp"
    if env.is_main:
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
    barrier(env)

    model_sd, optim_sd = get_state_dict(model, optimizer)
    dcp.save({"model": model_sd, "optim": optim_sd}, checkpoint_id=str(tmp))
    torch.save(rng_state(), tmp / f"rng_rank{env.rank}.pt")
    if env.is_main:
        torch.save({**trainer_state, "world_size": env.world_size}, tmp / "trainer_state.pt")
    barrier(env)

    # Each rank hashes the files it wrote, in parallel; rank 0 also covers shared files.
    mine = [
        p for p in tmp.iterdir() if p.name.startswith(f"__{env.rank}_") or p.name == f"rng_rank{env.rank}.pt"
    ]
    if env.is_main:
        mine += [tmp / ".metadata", tmp / "trainer_state.pt"]
    files = _gather_dicts(
        {p.name: {"bytes": p.stat().st_size, "sha256": _sha256(p) if checksums else None} for p in mine}, env
    )
    write_s = time.perf_counter() - t0
    info = {
        "step": step,
        "path": str(final),
        "bytes": sum(f["bytes"] for f in files.values()),
        "write_s": write_s,
        "world_size": env.world_size,
    }
    if env.is_main:
        manifest = {
            "format": 1,
            "step": step,
            "world_size": env.world_size,
            "created_unix": time.time(),
            "torch": torch.__version__,
            "files": files,
        }
        (tmp / MANIFEST).write_text(json.dumps(manifest, indent=1))
        if final.exists():
            shutil.rmtree(final)
        os.replace(tmp, final)  # atomic publish
        if keep_last > 0:
            apply_retention(root, keep_last, protect=final)
    barrier(env)
    return info


def validate(path: Path, checksums: bool, env: DistEnv | None = None) -> None:
    """Raise CheckpointError if `path` is incomplete or corrupted. Checksums split across ranks."""
    err = _local_errors(path, checksums, env)
    # Every rank reaches this collective, even when its local check failed early.
    if env is not None and env.is_distributed:
        flag = torch.tensor([1.0 if err else 0.0], device=env.device)
        if all_reduce(flag, env, "max").item() > 0 and not err:
            err = f"{path}: integrity check failed on another rank"
    if err:
        raise CheckpointError(err)


def _local_errors(path: Path, checksums: bool, env: DistEnv | None) -> str:
    man_path = path / MANIFEST
    if not man_path.is_file():
        return f"{path}: no {MANIFEST} (incomplete checkpoint)"
    try:
        files = json.loads(man_path.read_text())["files"]
        names = sorted(files)
        [files[n]["bytes"] for n in names]  # noqa: B018 (schema check)
    except (json.JSONDecodeError, KeyError, TypeError) as e:
        return f"{path}: unreadable manifest: {e!r}"
    rank, world = (env.rank, env.world_size) if env else (0, 1)
    err = ""
    for i, name in enumerate(names):
        f, meta = path / name, files[name]
        if not f.is_file():
            err = f"{path}: missing file {name}"
        elif f.stat().st_size != meta["bytes"]:
            err = f"{path}: size mismatch for {name} ({f.stat().st_size} != {meta['bytes']})"
        elif checksums and meta.get("sha256") and i % world == rank and _sha256(f) != meta["sha256"]:
            err = f"{path}: sha256 mismatch for {name} (corrupted)"
        if err:
            break
    return err


def list_checkpoints(root: str | Path) -> list[Path]:
    root = Path(root)
    if not root.is_dir():
        return []
    ckpts = [
        p for p in root.iterdir() if p.is_dir() and p.name.startswith(PREFIX) and not p.name.endswith(".tmp")
    ]
    return sorted(ckpts, key=step_of)


def find_latest_valid(root: str | Path, checksums: bool = False, log=print) -> Path | None:
    for p in reversed(list_checkpoints(root)):
        try:
            validate(p, checksums)
            return p
        except CheckpointError as e:
            log(f"[checkpoint] skipping invalid checkpoint: {e}")
    return None


def apply_retention(root: Path, keep_last: int, protect: Path | None = None) -> None:
    ckpts = list_checkpoints(root)
    for p in ckpts[:-keep_last]:
        if p != protect:  # never delete the checkpoint just written (e.g. after a rollback resume)
            shutil.rmtree(p, ignore_errors=True)
    newest = step_of(ckpts[-1]) if ckpts else -1
    for p in root.glob(f"{PREFIX}*.tmp"):
        if step_of(p) < newest:
            shutil.rmtree(p, ignore_errors=True)  # stale partial writes from crashed runs


def load(
    path: str | Path, model: nn.Module, optimizer: torch.optim.Optimizer, env: DistEnv, checksums: bool = True
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load into an already-wrapped model/optimizer. Returns (trainer_state, timing info)."""
    t0 = time.perf_counter()
    path = Path(path)
    validate(path, checksums, env)
    model_sd, optim_sd = get_state_dict(model, optimizer)
    state: dict[str, Any] = {"model": model_sd, "optim": optim_sd}
    dcp.load(state, checkpoint_id=str(path))
    set_state_dict(model, optimizer, model_state_dict=state["model"], optim_state_dict=state["optim"])
    trainer_state = torch.load(path / "trainer_state.pt", weights_only=False)  # our own trusted file
    rng_file = path / f"rng_rank{env.rank}.pt"
    rng_restored = trainer_state.get("world_size") == env.world_size and rng_file.is_file()
    if rng_restored:
        set_rng_state(torch.load(rng_file, weights_only=False))
    return trainer_state, {
        "read_s": time.perf_counter() - t0,
        "rng_restored": rng_restored,
        "path": str(path),
    }


def load_model_weights(path: str | Path, model: nn.Module) -> nn.Module:
    """Load only model weights from a (possibly sharded) checkpoint into an unwrapped, single-process
    model -- e.g. to compare runs across parallelism strategies or to run inference."""
    sd = model.state_dict()
    dcp.load({"model": sd}, checkpoint_id=str(path))
    model.load_state_dict(sd)
    return model
