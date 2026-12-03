"""Minimal DDP comm/compute overlap reproduction (no Scalefront model, trainer or data).

A stack of Linear layers under plain DDP + bf16 autocast. For each DDP option set, measures step time
and the fraction of NCCL kernel time overlapped with compute kernels (same trace analysis as
`scalefront profile`). Isolates whether zero overlap comes from this environment or from our model.

    torchrun --standalone --nproc_per_node=4 scripts/ddp_overlap_repro.py --out repro.json
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP

from scalefront.profiling import analyze_trace

VARIANTS = {
    "default": {},
    "no_bucket_view": {"gradient_as_bucket_view": False},
    "bucket_view": {"gradient_as_bucket_view": True},
    "static_graph": {"gradient_as_bucket_view": True, "static_graph": True},
}


def step(model: nn.Module, opt: torch.optim.Optimizer, x: torch.Tensor) -> None:
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = model(x).float().pow(2).mean()
    loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, default=16)
    ap.add_argument("--width", type=int, default=4096)
    ap.add_argument("--tokens", type=int, default=8192)
    ap.add_argument("--out")
    a = ap.parse_args()
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)
    dist.init_process_group("nccl", device_id=dev)
    rank = dist.get_rank()
    x = torch.randn(a.tokens, a.width, device=dev)
    results: dict = {"world_size": dist.get_world_size(), "torch": torch.__version__}
    results["nccl"] = ".".join(map(str, torch.cuda.nccl.version()))
    for name, kw in [("no_ddp", None), *VARIANTS.items()]:
        torch.manual_seed(0)
        layers = [m for _ in range(a.layers) for m in (nn.Linear(a.width, a.width), nn.GELU())]
        model: nn.Module = nn.Sequential(*layers).to(dev)
        if kw is not None:
            model = DDP(model, device_ids=[local], **kw)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=True)
        for _ in range(5):
            step(model, opt, x)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(10):
            step(model, opt, x)
        torch.cuda.synchronize()
        res = {"step_ms": (time.perf_counter() - t0) / 10 * 1e3}
        if kw is not None:
            acts = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
            with torch.profiler.profile(activities=acts) as prof:
                for _ in range(3):
                    step(model, opt, x)
                torch.cuda.synchronize()
            with tempfile.TemporaryDirectory() as d:
                path = os.path.join(d, "t.json")
                prof.export_chrome_trace(path)
                res |= analyze_trace(path)
        results[name] = res
        if rank == 0:
            print(name, json.dumps(res), flush=True)
        del model, opt
        torch.cuda.empty_cache()
    if rank == 0 and a.out:
        with open(a.out, "w") as f:
            json.dump(results, f, indent=1)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
