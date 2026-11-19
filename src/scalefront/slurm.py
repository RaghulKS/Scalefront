"""Thin SLURM orchestration: render sbatch scripts, submit, query, cancel, fetch logs, diagnose failures.

Launch model: one `torchrun` per node (`srun --ntasks-per-node=1`), each spawning `gpus_per_node`
workers that rendezvous through c10d on the first node. This guarantees exactly nodes x gpus_per_node
workers. Launching torchrun once per *task* with ntasks-per-node=gpus would create duplicate groups.
"""

from __future__ import annotations

import json
import re
import shlex
import subprocess
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

Runner = Callable[..., subprocess.CompletedProcess]


@dataclass
class JobSpec:
    name: str = "scalefront"
    args: list[str] = field(default_factory=lambda: ["doctor"])  # `scalefront` CLI arguments
    nodes: int = 1
    gpus_per_node: int = 1
    cpus_per_task: int = 8
    mem: str = "64G"
    time: str = "01:00:00"
    partition: str | None = None
    account: str | None = None
    qos: str | None = None
    constraint: str | None = None  # e.g. "ampere" (verify feature names with `sinfo -o "%f"`)
    exclusive: bool = False  # whole nodes: required for clean scaling benchmarks on shared clusters
    log_dir: str = "logs"
    venv: str = ".venv"
    env: dict[str, str] = field(default_factory=dict)  # e.g. NCCL_DEBUG=INFO, NCCL_SOCKET_IFNAME=ib0
    array: str | None = None  # e.g. "0-5%2"; task id available as $SLURM_ARRAY_TASK_ID

    @classmethod
    def from_yaml(cls, path: str | Path) -> JobSpec:
        data = yaml.safe_load(Path(path).read_text()) or {}
        unknown = set(data) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown job keys: {sorted(unknown)}")
        if isinstance(data.get("time"), int):  # YAML 1.1 reads unquoted 1:00:00 as sexagesimal seconds
            s = data["time"]
            data["time"] = f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"
        return cls(**data)


def render_sbatch(spec: JobSpec) -> str:
    out_pat = f"{spec.log_dir}/%x-%A_%a.out" if spec.array else f"{spec.log_dir}/%x-%j.out"
    directives = {
        "job-name": spec.name,
        "nodes": spec.nodes,
        "ntasks-per-node": 1,
        "cpus-per-task": spec.cpus_per_task,
        "mem": spec.mem,
        "time": spec.time,
        "output": out_pat,
        "partition": spec.partition,
        "account": spec.account,
        "qos": spec.qos,
        "constraint": spec.constraint,
        "array": spec.array,
    }
    if spec.gpus_per_node:
        directives["gres"] = f"gpu:{spec.gpus_per_node}"
    lines = ["#!/bin/bash"] + [f"#SBATCH --{k}={v}" for k, v in directives.items() if v is not None]
    if spec.exclusive:
        lines.append("#SBATCH --exclusive")
    nproc = max(spec.gpus_per_node, 1)
    exports = "\n".join(f"export {k}={shlex.quote(str(v))}" for k, v in spec.env.items())
    args = " ".join(shlex.quote(a) for a in spec.args)
    lines.append(f"""set -euo pipefail
source {shlex.quote(spec.venv)}/bin/activate
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_PORT=$((20000 + SLURM_JOB_ID % 20000))
export SRUN_CPUS_PER_TASK=$SLURM_CPUS_PER_TASK  # Slurm >= 22.05: srun no longer inherits it
export OMP_NUM_THREADS=$(( SLURM_CPUS_PER_TASK / {nproc} > 0 ? SLURM_CPUS_PER_TASK / {nproc} : 1 ))
{exports}
echo "[sbatch] job=$SLURM_JOB_ID nodes=$SLURM_JOB_NODELIST master=$MASTER_ADDR:$MASTER_PORT nproc={nproc}"
srun --kill-on-bad-exit=1 --ntasks-per-node=1 \\
  torchrun --nnodes="$SLURM_NNODES" --nproc_per_node={nproc} \\
  --rdzv_id="$SLURM_JOB_ID" --rdzv_backend=c10d --rdzv_endpoint="$MASTER_ADDR:$MASTER_PORT" \\
  -m scalefront {args}
""")
    return "\n".join(lines)


# ---------------------------------------------------------------- scheduler client

LOG_PATTERNS = [
    (
        r"CUDA out of memory|OutOfMemoryError",
        "GPU out of memory: reduce micro_batch_size, enable activation checkpointing, or switch to FSDP",
    ),
    (
        r"Watchdog caught collective operation timeout|NCCL.*[Tt]imeout",
        "NCCL collective timeout: a rank hung or "
        "died; check rank imbalance, per-rank logs, and dist_timeout_s",
    ),
    (
        r"NCCL (WARN|error)|ncclSystemError|ncclInternalError",
        "NCCL error: check NCCL_DEBUG=INFO output, NCCL_SOCKET_IFNAME / IB configuration",
    ),
    (
        r"DUE TO TIME LIMIT",
        "wall-time limit hit: resume from the latest checkpoint with checkpoint.resume=auto",
    ),
    (r"DUE TO PREEMPTION", "job preempted: resume from the latest checkpoint"),
    (r"configuration error", "invalid Scalefront config (see message)"),
    (r"\[fault-injection\]", "injected failure (expected in recovery experiments)"),
    (
        r"RendezvousTimeoutError|RendezvousConnectionError",
        "torchrun rendezvous failed: verify MASTER_ADDR is reachable from all nodes and the port is free",
    ),
]


class SlurmClient:
    def __init__(self, registry: str | Path = ".scalefront/jobs.jsonl", runner: Runner = subprocess.run):
        self.registry = Path(registry)
        self.run = runner

    def _call(self, *cmd: str) -> str:
        r = self.run(list(cmd), capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"{' '.join(cmd)} failed ({r.returncode}): {r.stderr.strip()}")
        return r.stdout.strip()

    def submit(
        self, spec: JobSpec, script_dir: str | Path = ".scalefront/scripts", dry_run: bool = False
    ) -> str:
        script = render_sbatch(spec)
        path = Path(script_dir) / f"{spec.name}-{int(time.time())}.sbatch"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(script)
        if dry_run:
            return str(path)
        Path(spec.log_dir).mkdir(parents=True, exist_ok=True)
        job_id = self._call("sbatch", "--parsable", str(path)).split(";")[0]
        self._record(
            {
                "job_id": job_id,
                "name": spec.name,
                "script": str(path),
                "submitted": time.time(),
                "spec": asdict(spec),
            }
        )
        return job_id

    def _record(self, rec: dict[str, Any]) -> None:
        self.registry.parent.mkdir(parents=True, exist_ok=True)
        with open(self.registry, "a") as f:
            f.write(json.dumps(rec) + "\n")

    def jobs(self) -> list[dict[str, Any]]:
        if not self.registry.exists():
            return []
        return [json.loads(x) for x in self.registry.read_text().splitlines() if x.strip()]

    def status(self, job_id: str) -> dict[str, str]:
        try:
            out = self._call(
                "sacct", "-j", job_id, "-X", "-n", "-P", "-o", "JobID,JobName,State,ExitCode,Elapsed,NodeList"
            )
        except RuntimeError:  # accounting disabled / unavailable -> fall back to squeue
            out = ""
        for line in out.splitlines():
            jid, name, state, code, elapsed, nodes = line.split("|")
            if jid.split("_")[0] == job_id.split("_")[0]:
                return {
                    "job_id": jid,
                    "name": name,
                    "state": state.split()[0],
                    "exit_code": code,
                    "elapsed": elapsed,
                    "nodes": nodes,
                }
        out = self._call("squeue", "-h", "-j", job_id, "-o", "%i|%j|%T|%M|%R")
        if out:
            jid, name, state, elapsed, reason = out.splitlines()[0].split("|")
            return {"job_id": jid, "name": name, "state": state, "elapsed": elapsed, "reason": reason}
        return {"job_id": job_id, "state": "UNKNOWN"}

    def cancel(self, job_id: str) -> None:
        self._call("scancel", job_id)

    def log_path(self, job_id: str) -> Path | None:
        for rec in self.jobs():
            if rec["job_id"] == job_id:
                return Path(rec["spec"]["log_dir"]) / f"{rec['name']}-{job_id}.out"
        hits = sorted(Path("logs").glob(f"*-{job_id}*.out"))
        return hits[0] if hits else None

    def logs(self, job_id: str, tail: int = 50) -> str:
        p = self.log_path(job_id)
        if p is None or not p.exists():
            return f"(no log found for job {job_id})"
        return "\n".join(p.read_text(errors="replace").splitlines()[-tail:])

    def diagnose(self, job_id: str) -> dict[str, Any]:
        st = self.status(job_id)
        p = self.log_path(job_id)
        text = p.read_text(errors="replace") if p and p.exists() else ""
        findings = [hint for pat, hint in LOG_PATTERNS if re.search(pat, text)]
        last_error = next((ln for ln in reversed(text.splitlines()) if re.search(r"Error|error:", ln)), None)
        return {**st, "log": str(p) if p else None, "findings": findings, "last_error_line": last_error}
