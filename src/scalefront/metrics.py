"""Instrumentation: JSONL metrics, phase timers, memory/utilization probes, run metadata, scaling math.

Measurement policy:
  * timing="basic": no extra synchronization in the hot path. Throughput is computed per log interval
    as (global tokens in interval) / (rank-0 wall time between two synchronized log points). Ranks are
    lock-stepped by gradient collectives, so rank-0 wall time is the global elapsed time.
  * timing="breakdown": CUDA events bracket data-wait / H2D / forward / backward / optimizer and are
    read once per step (one event sync per step). This perturbs overlap slightly; use for attribution,
    not for headline throughput.
"""

from __future__ import annotations

import json
import os
import platform
import socket
import statistics
import subprocess
import time
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch


class JsonlLogger:
    def __init__(self, path: Path | None):
        self.f = None
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            self.f = open(path, "a", buffering=1)  # noqa: SIM115 (long-lived, closed in close())

    def log(self, kind: str, **fields: Any) -> None:
        if self.f:
            self.f.write(json.dumps({"kind": kind, "time": time.time(), **fields}) + "\n")

    def close(self) -> None:
        if self.f:
            self.f.close()


class PhaseTimer:
    """Accumulates per-phase durations (seconds) for one optimizer step."""

    def __init__(self, device: torch.device, enabled: bool):
        self.enabled = enabled
        self.cuda = enabled and device.type == "cuda"
        self.totals: dict[str, float] = defaultdict(float)
        self._pending: list[tuple[str, Any, Any]] = []

    @contextmanager
    def phase(self, name: str):
        if not self.enabled:
            yield
            return
        if self.cuda:
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            yield
            e.record()
            self._pending.append((name, s, e))
        else:
            t = time.perf_counter()
            yield
            self.totals[name] += time.perf_counter() - t

    def add_host(self, name: str, seconds: float) -> None:
        self.totals[name] += seconds

    def collect(self) -> dict[str, float]:
        if self._pending:
            self._pending[-1][2].synchronize()
            for name, s, e in self._pending:
                self.totals[name] += s.elapsed_time(e) / 1000.0
            self._pending.clear()
        out, self.totals = dict(self.totals), defaultdict(float)
        return out


def memory_stats(device: torch.device) -> dict[str, float]:
    if device.type != "cuda":
        return {}
    gib = 1024**3
    return {
        "mem_allocated_gib": torch.cuda.memory_allocated(device) / gib,
        "mem_reserved_gib": torch.cuda.memory_reserved(device) / gib,
        "mem_peak_allocated_gib": torch.cuda.max_memory_allocated(device) / gib,
        "mem_peak_reserved_gib": torch.cuda.max_memory_reserved(device) / gib,
    }


def gpu_utilization(device: torch.device) -> float | None:
    """Instantaneous NVML GPU utilization % (sampled, coarse). None if NVML unavailable."""
    if device.type != "cuda":
        return None
    try:
        return float(torch.cuda.utilization(device))
    except Exception:
        return None


class CpuMeter:
    """Process CPU utilization (% of one core) between calls, via stdlib process_time."""

    def __init__(self) -> None:
        self.t, self.c = time.perf_counter(), time.process_time()

    def read(self) -> float:
        t, c = time.perf_counter(), time.process_time()
        pct = 100.0 * (c - self.c) / max(t - self.t, 1e-9)
        self.t, self.c = t, c
        return pct


# Dense (non-sparse) peak tensor throughput, TFLOP/s, from NVIDIA datasheets. Used ONLY for the
# *estimated* MFU figure; never reported as a measured counter.
PEAK_TFLOPS = {
    ("A100", "bf16"): 312.0,
    ("A100", "fp16"): 312.0,
    ("A100", "fp32"): 19.5,  # fp32 = non-TF32 FMA
    ("L40S", "bf16"): 362.05,
    ("L40S", "fp16"): 362.05,
    ("L40S", "fp32"): 91.6,
    ("V100", "fp16"): 125.0,
    ("V100", "fp32"): 15.7,
    ("H100", "bf16"): 989.0,
    ("H100", "fp16"): 989.0,
    ("H100", "fp32"): 67.0,
}


def peak_tflops(device_name: str, precision: str) -> float | None:
    for (key, prec), v in PEAK_TFLOPS.items():
        if key in device_name and prec == precision:
            return v
    return None


def run_metadata() -> dict[str, Any]:
    def git(*args: str) -> str | None:
        try:
            return subprocess.check_output(["git", *args], stderr=subprocess.DEVNULL, text=True).strip()
        except Exception:
            return None

    meta: dict[str, Any] = {
        "hostname": socket.gethostname(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "git_sha": git("rev-parse", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain")),
        "source_tree": None,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_nodelist": os.environ.get("SLURM_JOB_NODELIST"),
        "cpu_count": os.cpu_count(),
    }
    if meta["git_sha"] is None and Path(".git_sha").exists():
        # tree deployed without .git (e.g. `git archive` to a cluster): sync writes the source commit here
        parts = Path(".git_sha").read_text().split() + [None, None]
        meta["git_sha"], meta["source_tree"] = parts[0], parts[1]
    if torch.cuda.is_available():
        meta["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        meta["nccl"] = ".".join(map(str, torch.cuda.nccl.version())) if hasattr(torch.cuda, "nccl") else None
        try:
            meta["driver"] = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
            ).splitlines()[0]
        except Exception:
            meta["driver"] = None
    return meta


# ---------------------------------------------------------------- scaling math


def speedup(throughput_n: float, throughput_1: float) -> float:
    return throughput_n / throughput_1


def scaling_efficiency(throughput_n: float, throughput_1: float, n: int) -> float:
    """Same formula for strong scaling (fixed global batch) and weak scaling (fixed per-GPU batch):
    measured aggregate throughput relative to n x single-GPU throughput. What differs is the workload
    definition, which the caller must keep fixed accordingly."""
    return throughput_n / (n * throughput_1)


def summarize(values: list[float]) -> dict[str, float]:
    if not values:
        return {"n": 0}
    vs = sorted(values)
    q = statistics.quantiles(vs, n=4) if len(vs) >= 2 else [vs[0]] * 3
    return {
        "n": len(vs),
        "median": statistics.median(vs),
        "mean": statistics.fmean(vs),
        "min": vs[0],
        "max": vs[-1],
        "p25": q[0],
        "p75": q[2],
        "stdev": statistics.stdev(vs) if len(vs) > 1 else 0.0,
    }
