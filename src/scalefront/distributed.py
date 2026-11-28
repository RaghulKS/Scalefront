"""Process-group lifecycle, device/backend selection, collectives, and DDP / FSDP2 wrapping."""

from __future__ import annotations

import datetime
import os
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
from torch import nn

from scalefront.config import ConfigError, TrainConfig


@dataclass
class DistEnv:
    rank: int = 0
    local_rank: int = 0
    world_size: int = 1
    local_world_size: int = 1
    device: torch.device = torch.device("cpu")
    backend: str | None = None

    @property
    def is_distributed(self) -> bool:
        return self.backend is not None

    @property
    def is_main(self) -> bool:
        return self.rank == 0

    @property
    def num_nodes(self) -> int:
        return max(1, self.world_size // max(1, self.local_world_size))


def _resolve_device(cfg: TrainConfig, local_rank: int) -> torch.device:
    if cfg.device == "cpu" or (cfg.device == "auto" and not torch.cuda.is_available()):
        return torch.device("cpu")
    if not torch.cuda.is_available():
        raise ConfigError("device=cuda requested but CUDA is not available")
    if local_rank >= torch.cuda.device_count():
        raise ConfigError(f"LOCAL_RANK={local_rank} but only {torch.cuda.device_count()} visible GPUs")
    torch.cuda.set_device(local_rank)
    return torch.device("cuda", local_rank)


def init_distributed(cfg: TrainConfig) -> DistEnv:
    """Initialize from torchrun/SLURM env (RANK, WORLD_SIZE, LOCAL_RANK, MASTER_ADDR/PORT)."""
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    local_world = int(os.environ.get("LOCAL_WORLD_SIZE", str(world)))
    device = _resolve_device(cfg, local_rank)

    if cfg.strategy == "single":
        if world > 1:
            raise ConfigError(f"strategy=single but WORLD_SIZE={world}; use ddp or fsdp")
        return DistEnv(device=device)

    backend = cfg.backend
    if backend == "auto":
        backend = "nccl" if device.type == "cuda" else "gloo"
    if backend == "nccl" and device.type != "cuda":
        raise ConfigError("NCCL backend requires CUDA; refusing to silently fall back to gloo")
    if backend == "nccl" and not dist.is_nccl_available():
        raise ConfigError("this PyTorch build has no NCCL support")
    if backend == "gloo" and not dist.is_gloo_available():
        raise ConfigError("this PyTorch build has no gloo support")
    if "MASTER_ADDR" not in os.environ:
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "29500")
    kwargs: dict[str, Any] = {}
    if backend == "nccl":
        kwargs["device_id"] = device  # eager NCCL communicator init bound to this GPU
    timeout = datetime.timedelta(seconds=cfg.dist_timeout_s)
    if os.environ.get("TORCHELASTIC_USE_AGENT_STORE") == "True":
        # torchrun's agent store outlives worker restarts. Namespace keys per restart attempt so a
        # restarted group can never read the previous attempt's (dead) peer addresses -- observed as
        # gloo "Connection refused" races after --max-restarts (docs/progress.md, debugging case 1).
        attempt = os.environ.get("TORCHELASTIC_RESTART_COUNT", "0")
        addr, port = os.environ["MASTER_ADDR"], int(os.environ["MASTER_PORT"])
        store = dist.TCPStore(addr, port, world, is_master=False, timeout=timeout)
        kwargs["store"] = dist.PrefixStore(f"scalefront/attempt_{attempt}", store)
    dist.init_process_group(backend=backend, rank=rank, world_size=world, timeout=timeout, **kwargs)
    return DistEnv(rank, local_rank, world, local_world, device, backend)


def cleanup() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def barrier(env: DistEnv) -> None:
    if env.is_distributed:
        if env.backend == "nccl":
            dist.barrier(device_ids=[env.device.index])
        else:
            dist.barrier()


def all_reduce(t: torch.Tensor, env: DistEnv, op: str = "mean") -> torch.Tensor:
    if not env.is_distributed:
        return t
    if op == "mean":
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
        t /= env.world_size
    else:
        dist.all_reduce(
            t, op={"sum": dist.ReduceOp.SUM, "max": dist.ReduceOp.MAX, "min": dist.ReduceOp.MIN}[op]
        )
    return t


def all_gather_floats(values: list[float], env: DistEnv) -> list[list[float]]:
    """Gather a small float vector from every rank -> [world][len(values)]."""
    t = torch.tensor(values, dtype=torch.float64, device=env.device)
    if not env.is_distributed:
        return [t.tolist()]
    out = [torch.empty_like(t) for _ in range(env.world_size)]
    dist.all_gather(out, t)
    return [o.tolist() for o in out]


def broadcast_object(obj, env: DistEnv, src: int = 0):
    if not env.is_distributed:
        return obj
    box = [obj]
    dist.broadcast_object_list(box, src=src, device=env.device if env.backend == "nccl" else None)
    return box[0]


def wrap_model(model: nn.Module, cfg: TrainConfig, env: DistEnv) -> nn.Module:
    """Apply the parallelism strategy. Activation checkpointing must already be configured."""
    if cfg.strategy == "single":
        return model.to(env.device)
    if cfg.strategy == "ddp":
        from torch.nn.parallel import DistributedDataParallel as DDP

        model = model.to(env.device)
        ddp = DDP(
            model,
            device_ids=[env.device.index] if env.device.type == "cuda" else None,
            bucket_cap_mb=cfg.ddp_bucket_cap_mb,
            gradient_as_bucket_view=True,
        )
        if cfg.ddp_bf16_grad_comm:
            if env.backend != "nccl":
                raise ConfigError("ddp_bf16_grad_comm needs the NCCL backend")
            from torch.distributed.algorithms.ddp_comm_hooks.default_hooks import bf16_compress_hook

            ddp.register_comm_hook(None, bf16_compress_hook)
        return ddp
    # FSDP2: shard each Transformer block as its own unit (one all-gather / reduce-scatter per block),
    # then the root (embedding, final norm, LM head). Params are DTensors sharded on dim 0.
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

    # ponytail: full model materialized per device before sharding; switch to meta-device init +
    # to_empty() once models no longer fit unsharded in one GPU's memory (~>5B params on 40GB).
    model = model.to(env.device)
    mesh = init_device_mesh(env.device.type, (env.world_size,))
    mp = MixedPrecisionPolicy(
        param_dtype=torch.bfloat16 if cfg.precision == "bf16" else None,
        reduce_dtype=torch.float32,  # reduce-scatter gradients in fp32 for numerical safety
    )
    blocks = list(model.get_submodule("blocks").children())
    for i, block in enumerate(blocks):
        # The last block's params are needed immediately in backward; don't reshard them.
        reshard = cfg.fsdp_reshard_after_forward and i < len(blocks) - 1
        fully_shard(block, mesh=mesh, mp_policy=mp, reshard_after_forward=reshard)
    fully_shard(model, mesh=mesh, mp_policy=mp, reshard_after_forward=cfg.fsdp_reshard_after_forward)
    if cfg.fsdp_explicit_prefetch > 0:
        n = cfg.fsdp_explicit_prefetch
        for i, block in enumerate(blocks):
            block.set_modules_to_forward_prefetch(blocks[i + 1 : i + 1 + n])  # type: ignore[operator]
            block.set_modules_to_backward_prefetch(blocks[max(0, i - n) : i][::-1])  # type: ignore[operator]
    return model


def unwrap(model: nn.Module) -> nn.Module:
    return model.module if hasattr(model, "module") and isinstance(model.module, nn.Module) else model
