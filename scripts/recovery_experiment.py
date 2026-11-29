"""Experiment H: checkpoint cost and crash recovery, measured end to end on real hardware.

For each strategy: (1) uninterrupted reference run with periodic checkpoints; (2) identical run where a
worker hard-crashes (os._exit) after step F; (3) resume from the latest valid checkpoint; then compare final
weights against the reference and report checkpoint write/read times, sizes, lost progress and recovery
latency. Optionally (4) the same crash under `torchrun --max-restarts=1` (automatic restart).

    python scripts/recovery_experiment.py --nproc 4 --strategy ddp fsdp --model medium
Writes benchmarks/results/recovery/<strategy>_<model>_<nproc>gpu.json
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch

from scalefront.checkpoint import list_checkpoints, load_model_weights
from scalefront.config import load_config
from scalefront.model import Transformer


def launch(
    nproc: int, overrides: list[str], log: Path, extra: tuple[str, ...] = ()
) -> tuple[int, float, str]:
    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        f"--nproc_per_node={nproc}",
        *extra,
        "-m",
        "scalefront",
        "train",
        "-c",
        "configs/training/bench_medium.yaml",
    ]
    for o in overrides:
        cmd += ["-s", o]
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True)
    log.write_text(r.stdout + r.stderr)
    return r.returncode, time.time() - t0, r.stdout + r.stderr


def events(run_dir: Path, kind: str) -> list[dict]:
    rows = [json.loads(x) for x in (run_dir / "metrics.jsonl").read_text().splitlines() if x.strip()]
    return [r for r in rows if r["kind"] == kind]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nproc", type=int, default=2)
    ap.add_argument("--strategy", nargs="+", default=["ddp", "fsdp"])
    ap.add_argument("--model", default="medium")
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--interval", type=int, default=40)
    ap.add_argument("--fail-at", type=int, default=100)
    ap.add_argument("--work", default="/tmp/sf_recovery")
    ap.add_argument("--out", default="benchmarks/results/recovery")
    ap.add_argument("--set", nargs="*", default=[], help="extra overrides, e.g. device=cpu")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for strategy in a.strategy:
        work = Path(a.work) / f"{strategy}_{a.model}"
        shutil.rmtree(work, ignore_errors=True)
        base = [
            f"strategy={strategy}",
            f"model.preset={a.model}",
            f"max_steps={a.steps}",
            "log_interval=10",
            "warmup_steps=10",
            f"out_dir={work}",
            "deterministic=true",
            "micro_batch_size=4",
            "checkpoint.keep_last=10",
            "checkpoint.verify_checksums=true",
            *a.set,
        ]
        res: dict = {
            "strategy": strategy,
            "model": a.model,
            "nproc": a.nproc,
            "steps": a.steps,
            "checkpoint_interval": a.interval,
            "fail_at_step": a.fail_at,
        }
        # (1) reference with periodic checkpoints
        rc, t_ref, _ = launch(
            a.nproc,
            [*base, "run_name=ref", f"checkpoint.dir={work}/ck_ref", f"checkpoint.interval={a.interval}"],
            work / "ref.log",
        )
        assert rc == 0, (work / "ref.log").read_text()[-3000:]
        ck = events(work / "ref", "checkpoint")
        res["reference_wall_s"] = t_ref
        res["checkpoint_write_s"] = [c["write_s"] for c in ck]
        res["checkpoint_bytes"] = ck[-1]["bytes"]
        step_time = [r["step_time_s"] for r in events(work / "ref", "train")][2:]
        res["median_step_time_s"] = sorted(step_time)[len(step_time) // 2]
        # (2) crash after fail_at
        rc, t_crash, out_txt = launch(
            a.nproc,
            [
                *base,
                "run_name=crash",
                f"checkpoint.dir={work}/ck_crash",
                f"checkpoint.interval={a.interval}",
                f"fail_at_step={a.fail_at}",
                "fail_rank=1",
                "fail_mode=exit",
            ],
            work / "crash.log",
        )
        res["crash_returncode"], res["crash_wall_s"] = rc, t_crash
        res["crash_detected"] = rc != 0 and "fault-injection" in out_txt
        last_ckpt = max(int(p.name.split("_")[1]) for p in list_checkpoints(work / "ck_crash"))
        res["last_valid_checkpoint_step"] = last_ckpt
        res["lost_steps"] = a.fail_at - last_ckpt
        res["lost_seconds_est"] = res["lost_steps"] * res["median_step_time_s"]
        # (3) resume
        rc, t_res, _ = launch(
            a.nproc,
            [*base, "run_name=resume", f"checkpoint.dir={work}/ck_crash", "checkpoint.resume=auto"],
            work / "resume.log",
        )
        assert rc == 0, (work / "resume.log").read_text()[-3000:]
        r_ev = events(work / "resume", "resume")[0]
        res["checkpoint_read_s"] = r_ev["read_s"]
        res["resume_wall_s"] = t_res
        res["rng_restored"] = r_ev["rng_restored"]
        # (3b) noise floor: a second uninterrupted run. GPU kernels with atomics (attention/embedding
        # backward) are not bitwise reproducible, so recovery is judged against run-to-run variation.
        rc, _, _ = launch(
            a.nproc,
            [*base, "run_name=ref2", f"checkpoint.dir={work}/ck_ref2", f"checkpoint.interval={a.steps}"],
            work / "ref2.log",
        )
        assert rc == 0, (work / "ref2.log").read_text()[-3000:]
        cfg = load_config("configs/training/bench_medium.yaml", [f"model.preset={a.model}"])

        def weights(ck: str, work: Path = work, cfg=cfg) -> dict[str, torch.Tensor]:
            return load_model_weights(list_checkpoints(work / ck)[-1], Transformer(cfg.model)).state_dict()

        def max_diff(x: dict[str, torch.Tensor], y: dict[str, torch.Tensor]) -> float:
            return max((x[k].float() - y[k].float()).abs().max().item() for k in x)

        w_ref, w_rec, w_ref2 = weights("ck_ref"), weights("ck_crash"), weights("ck_ref2")
        res["max_abs_weight_diff"] = max_diff(w_ref, w_rec)
        res["noise_floor_max_abs_weight_diff"] = max_diff(w_ref, w_ref2)
        res["bitwise_identical"] = all(torch.equal(w_ref[k], w_rec[k]) for k in w_ref)
        res["reference_runs_bitwise_identical"] = all(torch.equal(w_ref[k], w_ref2[k]) for k in w_ref)
        res["final_loss_reference"] = events(work / "ref", "train")[-1]["loss"]
        res["final_loss_reference_rerun"] = events(work / "ref2", "train")[-1]["loss"]
        res["final_loss_recovered"] = events(work / "resume", "train")[-1]["loss"]
        # (4) automatic restart under torchrun --max-restarts=1
        rc, t_auto, txt = launch(
            a.nproc,
            [
                *base,
                "run_name=auto",
                f"checkpoint.dir={work}/ck_auto",
                f"checkpoint.interval={a.interval}",
                "checkpoint.resume=auto",
                f"fail_at_step={a.fail_at}",
                "fail_rank=1",
            ],
            work / "auto.log",
            extra=("--max-restarts=1",),
        )
        res["auto_restart_ok"] = rc == 0 and bool(re.search(r"\[resume\].*at step", txt))
        res["auto_restart_wall_s"] = t_auto
        res["auto_restart_overhead_s"] = t_auto - t_ref
        name = f"{strategy}_{a.model}_{a.nproc}gpu"
        meta = json.loads((work / "ref" / "summary.json").read_text())["meta"]
        res["meta"] = meta
        (out / f"{name}.json").write_text(json.dumps(res, indent=1))
        print(json.dumps({k: v for k, v in res.items() if k != "meta"}, indent=1), flush=True)


if __name__ == "__main__":
    main()
