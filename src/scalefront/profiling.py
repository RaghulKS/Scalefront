"""Detailed profiling mode: torch.profiler traces + communication/computation overlap from GPU kernels.

Overlap is computed from the *trace* (kernel start/end timestamps on all CUDA streams), not estimated:
    comm      = union of intervals of NCCL kernels
    compute   = union of intervals of all other kernels
    overlap   = |comm ∩ compute| / |comm|
    exposed   = |comm| - |comm ∩ compute|   (communication time not hidden behind compute)
Caveat: an NCCL kernel is "busy" for its whole duration, including time spent waiting for peers, so
`comm` upper-bounds actual wire time.
"""

from __future__ import annotations

import contextlib
import gzip
import json
from pathlib import Path
from typing import Any

import torch


def make_profiler(run_dir: Path, rank: int, wait: int, warmup: int, active: int):
    acts = [torch.profiler.ProfilerActivity.CPU]
    if torch.cuda.is_available():
        acts.append(torch.profiler.ProfilerActivity.CUDA)
    trace_dir = run_dir / "traces"
    trace_dir.mkdir(parents=True, exist_ok=True)

    def on_ready(prof: torch.profiler.profile) -> None:
        path = trace_dir / f"trace_rank{rank}.json"
        prof.export_chrome_trace(str(path))
        summary = {"rank": rank, "overlap": analyze_trace(path), "top_kernels": top_ops(prof, 15)}
        (run_dir / f"profile_summary_rank{rank}.json").write_text(json.dumps(summary, indent=1))
        with open(path, "rb") as f, gzip.open(f"{path}.gz", "wb") as g:  # traces are large; keep gz
            g.write(f.read())
        path.unlink()

    return torch.profiler.profile(
        activities=acts,
        schedule=torch.profiler.schedule(wait=wait, warmup=warmup, active=active, repeat=1),
        on_trace_ready=on_ready,
        record_shapes=False,
        with_stack=False,
    )


def top_ops(prof: torch.profiler.profile, n: int) -> list[dict[str, Any]]:
    rows = []
    for e in prof.key_averages():
        dev_us = getattr(e, "device_time_total", 0.0) or getattr(e, "cuda_time_total", 0.0)
        rows.append(
            {
                "name": e.key,
                "count": e.count,
                "device_time_ms": dev_us / 1e3,
                "cpu_time_ms": e.cpu_time_total / 1e3,
            }
        )
    rows.sort(key=lambda r: r["device_time_ms"], reverse=True)
    return rows[:n]


def _union(iv: list[tuple[float, float]]) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for s, e in sorted(iv):
        if out and s <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


def _length(iv: list[tuple[float, float]]) -> float:
    return sum(e - s for s, e in iv)


def _intersect(a: list[tuple[float, float]], b: list[tuple[float, float]]) -> float:
    i = j = 0
    total = 0.0
    while i < len(a) and j < len(b):
        lo, hi = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if lo < hi:
            total += hi - lo
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return total


def overlap_stats(events: list[dict[str, Any]]) -> dict[str, Any]:
    comm: list[tuple[float, float]] = []
    comp: list[tuple[float, float]] = []
    for ev in events:
        if ev.get("ph") != "X" or ev.get("cat") != "kernel":
            continue
        iv = (float(ev["ts"]), float(ev["ts"]) + float(ev.get("dur", 0)))
        (comm if "nccl" in ev.get("name", "").lower() else comp).append(iv)
    cu, pu = _union(comm), _union(comp)
    c_len, p_len, both = _length(cu), _length(pu), _intersect(cu, pu)
    by_op: dict[str, list[tuple[float, float]]] = {}
    for ev in events:
        if ev.get("ph") == "X" and ev.get("cat") == "kernel" and "nccl" in ev.get("name", "").lower():
            op = ev["name"].split("(")[0].removeprefix("ncclDevKernel_")
            by_op.setdefault(op, []).append((float(ev["ts"]), float(ev["ts"]) + float(ev.get("dur", 0))))
    per_collective = {}
    for op, ivs in sorted(by_op.items()):
        u = _union(ivs)
        per_collective[op] = {
            "kernel_ms": _length(u) / 1e3,
            "overlap_fraction": _intersect(u, pu) / _length(u),
        }
    return {
        "comm_kernel_ms": c_len / 1e3,
        "compute_kernel_ms": p_len / 1e3,
        "overlap_ms": both / 1e3,
        "exposed_comm_ms": (c_len - both) / 1e3,
        "overlap_fraction": both / c_len if c_len else 0.0,
        "n_comm_kernels": len(comm),
        "n_compute_kernels": len(comp),
        "per_collective": per_collective,
    }


def analyze_trace(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    opener: Any = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        data = json.load(f)
    return overlap_stats(data.get("traceEvents", []))


def maybe_profiler(enabled: bool, run_dir: Path, rank: int, wait: int, warmup: int, active: int):
    return make_profiler(run_dir, rank, wait, warmup, active) if enabled else contextlib.nullcontext()
