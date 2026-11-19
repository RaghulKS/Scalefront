"""Collective-communication microbenchmark (launch under torchrun, which sets RANK/WORLD_SIZE).

Bandwidth conventions follow nccl-tests (PERFORMANCE.md):
    algbw = bytes / time
    busbw = algbw * 2(n-1)/n   for all_reduce
    busbw = algbw * (n-1)/n    for all_gather / reduce_scatter  (bytes = full, un-sharded buffer)
busbw is comparable to the hardware link bandwidth independent of rank count.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from scalefront.metrics import run_metadata

BUS_FACTOR = {
    "all_reduce": lambda n: 2 * (n - 1) / n,
    "all_gather": lambda n: (n - 1) / n,
    "reduce_scatter": lambda n: (n - 1) / n,
}


def bus_bandwidth(op: str, nbytes: int, seconds: float, world: int) -> tuple[float, float]:
    algbw = nbytes / seconds
    return algbw, algbw * BUS_FACTOR[op](world)


def _run_op(op: str, buf: torch.Tensor, shard: torch.Tensor) -> None:
    if op == "all_reduce":
        dist.all_reduce(buf)
    elif op == "all_gather":
        dist.all_gather_into_tensor(buf, shard)
    else:
        dist.reduce_scatter_tensor(shard, buf)


def run(
    sizes_mb: list[float], ops: list[str], iters: int, warmup: int, dtype: str, out: Path | None
) -> list[dict]:
    world, rank = int(os.environ["WORLD_SIZE"]), int(os.environ["RANK"])
    local = int(os.environ.get("LOCAL_RANK", 0))
    cuda = torch.cuda.is_available()
    if cuda:
        torch.cuda.set_device(local)
    device = torch.device("cuda", local) if cuda else torch.device("cpu")
    if cuda:
        dist.init_process_group("nccl", device_id=device)
    else:
        dist.init_process_group("gloo")
    dt = getattr(torch, dtype)
    results = []
    try:
        for op in ops:
            for mb in sizes_mb:
                numel = max(world, int(mb * 2**20 / dt.itemsize) // world * world)
                buf = torch.ones(numel, dtype=dt, device=device)
                shard = torch.ones(numel // world, dtype=dt, device=device)
                for _ in range(warmup):
                    _run_op(op, buf, shard)
                if cuda:
                    torch.cuda.synchronize()
                dist.barrier()
                t0 = time.perf_counter()
                for _ in range(iters):
                    _run_op(op, buf, shard)
                if cuda:
                    torch.cuda.synchronize()
                local_t = (time.perf_counter() - t0) / iters
                # slowest rank defines collective completion
                t = torch.tensor([local_t], device=device)
                dist.all_reduce(t, op=dist.ReduceOp.MAX)
                nbytes = numel * dt.itemsize
                algbw, busbw = bus_bandwidth(op, nbytes, t.item(), world)
                rec = {
                    "op": op,
                    "bytes": nbytes,
                    "time_s": t.item(),
                    "algbw_gbps": algbw / 1e9,
                    "busbw_gbps": busbw / 1e9,
                    "world_size": world,
                    "dtype": dtype,
                }
                results.append(rec)
                if rank == 0:
                    print(
                        f"{op:>14} {nbytes / 2**20:9.1f} MiB  {t.item() * 1e3:9.3f} ms  "
                        f"algbw {rec['algbw_gbps']:7.2f} GB/s  busbw {rec['busbw_gbps']:7.2f} GB/s",
                        flush=True,
                    )
        if rank == 0 and out is not None:
            out.parent.mkdir(parents=True, exist_ok=True)
            nodes = world // int(os.environ.get("LOCAL_WORLD_SIZE", world))
            payload: dict[str, Any] = {
                "results": results,
                "world_size": world,
                "num_nodes": nodes,
                "backend": dist.get_backend(),
                "meta": run_metadata(),
            }
            out.write_text(json.dumps(payload, indent=1))
    finally:
        dist.destroy_process_group()
    return results
