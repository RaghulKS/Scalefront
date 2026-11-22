"""Benchmark suites: one-variable-at-a-time ablations with repeats, run as isolated subprocesses.

Suite YAML:
    name: precision
    base: configs/training/bench_small.yaml       # TrainConfig YAML
    repeats: 3
    set: [max_steps=60, log_interval=10]          # overrides common to all variants
    scaling: strong | weak                        # optional: derive speedup/efficiency vs the nproc=1 variant
    variants:
      - {name: fp32, set: [precision=fp32]}
      - {name: bf16, set: [precision=bf16], nproc: 1}

Each (variant, repeat) is a fresh process (torchrun for nproc > 1), so CUDA state, allocator caches and
OOMs never leak between measurements. Failures are recorded with their status, never dropped.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import yaml

from scalefront.metrics import scaling_efficiency, speedup, summarize


def load_suite(path: str | Path) -> dict[str, Any]:
    suite = yaml.safe_load(Path(path).read_text())
    for key in ("name", "base", "variants"):
        if key not in suite:
            raise ValueError(f"suite {path} missing '{key}'")
    return suite


def variant_command(suite: dict[str, Any], v: dict[str, Any], out_dir: Path, rep: int) -> list[str]:
    nproc = int(v.get("nproc", suite.get("nproc", 1)))
    overrides = [
        *suite.get("set", []),
        *v.get("set", []),
        f"out_dir={out_dir.as_posix()}",
        f"run_name={v['name']}/rep{rep}",
        f"seed={suite.get('seed', 1234)}",
    ]
    args = ["train", "-c", str(suite["base"])]
    for o in overrides:
        args += ["-s", o]
    if nproc == 1 and not any(o.startswith("strategy=") and o != "strategy=single" for o in overrides):
        return [sys.executable, "-m", "scalefront", *args]
    port = 29500 + (os.getpid() + rep) % 1000
    return [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--nnodes=1",
        f"--nproc_per_node={nproc}",
        f"--master_port={port}",
        "-m",
        "scalefront",
        *args,
    ]


def _kill_group(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)  # type: ignore[attr-defined,unused-ignore]  # absent on Windows
    except (AttributeError, ProcessLookupError):  # Windows / already gone
        proc.kill()
    proc.wait()


def run_suite(
    path: str | Path,
    results_root: str | Path = "benchmarks/results",
    dry_run: bool = False,
    only: list[str] | None = None,
    timeout: int = 3600,
) -> dict[str, Any]:
    suite = load_suite(path)
    out_dir = Path(results_root) / suite["name"]
    runs = []
    for v in suite["variants"]:
        if only and v["name"] not in only:
            continue
        if int(v.get("nodes", 1)) > 1:
            print(f"[bench] skip {v['name']}: multi-node variant, submit via scripts/slurm (see docs)")
            continue
        for rep in range(int(suite.get("repeats", 1))):
            cmd = variant_command(suite, v, out_dir, rep)
            if dry_run:
                print(" ".join(cmd))
                continue
            run_dir = out_dir / v["name"] / f"rep{rep}"
            shutil.rmtree(run_dir, ignore_errors=True)  # never aggregate a previous run's artifacts
            run_dir.mkdir(parents=True)
            print(f"[bench] {suite['name']}/{v['name']} rep {rep}", flush=True)
            t0 = time.time()
            with open(run_dir / "stdout.log", "w") as log:
                # own session so a timeout kills torchrun AND its workers (no orphans holding GPUs)
                proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                try:
                    rc = proc.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    _kill_group(proc)
                    rc = -1
            status = (
                "ok"
                if rc == 0
                else (
                    "oom"
                    if list(run_dir.glob("summary_oom_rank*.json"))
                    else "timeout"
                    if rc == -1
                    else f"failed(rc={rc})"
                )
            )
            runs.append({"variant": v["name"], "rep": rep, "status": status, "wall_s": time.time() - t0})
            print(f"[bench]   -> {status} in {time.time() - t0:.0f}s", flush=True)
    if dry_run:
        return {}
    return aggregate(out_dir, suite, runs)


def _load_summaries(variant_dir: Path) -> list[dict[str, Any]]:
    out = []
    for rep in sorted(variant_dir.glob("rep*")):
        s = rep / "summary.json"
        if s.exists():
            out.append(json.loads(s.read_text()))
        elif list(rep.glob("summary_oom_rank*.json")):
            out.append({"status": "oom"})
        else:
            out.append({"status": "failed"})
    return out


def aggregate(
    out_dir: Path, suite: dict[str, Any], runs: list[dict[str, Any]] | None = None
) -> dict[str, Any]:
    """Aggregate per-variant medians across repeats from the raw summary.json files on disk."""
    variants: dict[str, Any] = {}
    for v in suite["variants"]:
        reps = _load_summaries(out_dir / v["name"])
        ok = [r for r in reps if r.get("status") == "ok"]
        rec: dict[str, Any] = {
            "nproc": int(v.get("nproc", suite.get("nproc", 1))),
            "set": v.get("set", []),
            "n_ok": len(ok),
            "n_total": len(reps),
            "statuses": [r.get("status") for r in reps],
        }
        if ok:

            def med(key: str, sub: str = "median", rs: list = ok) -> dict[str, float]:
                return summarize([r[key][sub] for r in rs if r.get(key) and r[key].get(sub) is not None])

            rec.update(
                {
                    "tokens_per_s": med("tokens_per_s"),
                    "step_time_s": med("step_time_s"),
                    "mfu_est": med("mfu_est"),
                    "peak_mem_allocated_gib": summarize(
                        [
                            r["peak_mem_allocated_gib"]
                            for r in ok
                            if r.get("peak_mem_allocated_gib") is not None
                        ]
                    ),
                    "final_train_loss": summarize(
                        [r["final_train_loss"] for r in ok if r.get("final_train_loss")]
                    ),
                    "final_val_loss": summarize([r["final_val_loss"] for r in ok if r.get("final_val_loss")]),
                    "global_batch_tokens": ok[0]["global_batch_tokens"],
                    "world_size": ok[0]["world_size"],
                    "num_nodes": ok[0].get("num_nodes", 1),
                    "device": ok[0]["device"],
                    "precision": ok[0]["precision"],
                    "strategy": ok[0]["strategy"],
                    "phases_s_per_step": {
                        k: v2["median"] for k, v2 in ok[0].get("phases_s_per_step", {}).items()
                    },
                }
            )
        variants[v["name"]] = rec
    result: dict[str, Any] = {
        "suite": suite["name"],
        "scaling": suite.get("scaling"),
        "repeats": suite.get("repeats", 1),
        "variants": variants,
        "runs": runs or [],
    }
    if suite.get("scaling"):
        base = next((r for r in variants.values() if r.get("world_size") == 1 and r["n_ok"]), None)
        ok = [r for r in variants.values() if r["n_ok"]]
        if suite["scaling"] == "strong":
            same = len({r["global_batch_tokens"] for r in ok}) <= 1
        else:
            same = len({r["global_batch_tokens"] // r["world_size"] for r in ok}) <= 1
        result["workload_invariant_ok"] = same  # strong: equal global batch; weak: equal per-GPU batch
        if base:
            t1 = base["tokens_per_s"]["median"]
            for r in variants.values():
                if r["n_ok"]:
                    tn, n = r["tokens_per_s"]["median"], r["world_size"]
                    r["speedup"], r["scaling_efficiency"] = speedup(tn, t1), scaling_efficiency(tn, t1, n)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "suite_summary.json").write_text(json.dumps(result, indent=1))
    return result
