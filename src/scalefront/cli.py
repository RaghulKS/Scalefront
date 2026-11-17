"""`scalefront` command-line interface."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys

from scalefront.config import ConfigError, load_config


def cmd_doctor(args: argparse.Namespace) -> int:
    import torch
    import torch.distributed as dist

    from scalefront.metrics import run_metadata

    info = run_metadata()
    info.update(
        {
            "cuda_available": torch.cuda.is_available(),
            "gpu_count": torch.cuda.device_count(),
            "bf16_supported": torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
            "nccl_available": dist.is_nccl_available(),
            "gloo_available": dist.is_gloo_available(),
            "fsdp2_available": _has_fsdp2(),
            "slurm": {
                k: v
                for k, v in os.environ.items()
                if k.startswith("SLURM_")
                and k
                in {
                    "SLURM_JOB_ID",
                    "SLURM_NNODES",
                    "SLURM_NTASKS",
                    "SLURM_GPUS_ON_NODE",
                    "SLURM_JOB_PARTITION",
                    "SLURM_JOB_NODELIST",
                    "SLURM_CPUS_PER_TASK",
                }
            },
            "torchrun_env": {
                k: os.environ[k]
                for k in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "MASTER_ADDR")
                if k in os.environ
            },
            "nvidia_smi": shutil.which("nvidia-smi") is not None,
            "sbatch": shutil.which("sbatch") is not None,
        }
    )
    if torch.cuda.is_available():
        info["devices"] = [
            {
                "index": i,
                "name": torch.cuda.get_device_name(i),
                "capability": ".".join(map(str, torch.cuda.get_device_capability(i))),
                "memory_gib": round(torch.cuda.get_device_properties(i).total_memory / 2**30, 1),
            }
            for i in range(torch.cuda.device_count())
        ]
        if torch.cuda.device_count() > 1:
            info["p2p_0_1"] = torch.cuda.can_device_access_peer(0, 1)
        if info["nvidia_smi"]:
            info["topology"] = subprocess.run(
                ["nvidia-smi", "topo", "-m"], capture_output=True, text=True
            ).stdout
    if args.json:
        print(json.dumps(info, indent=1, default=str))
    else:
        for k, v in info.items():
            print(f"{k:>16}: {v}" if not isinstance(v, str) or "\n" not in v else f"{k:>16}:\n{v}")
    problems = []
    if not info["gloo_available"]:
        problems.append("gloo unavailable: CPU distributed tests cannot run")
    if info["cuda_available"] and not info["nccl_available"]:
        problems.append("CUDA present but NCCL unavailable")
    for p in problems:
        print(f"[doctor] PROBLEM: {p}", file=sys.stderr)
    return 1 if problems else 0


def _has_fsdp2() -> bool:
    try:
        from torch.distributed.fsdp import fully_shard  # noqa: F401

        return True
    except ImportError:
        return False


def cmd_train(args: argparse.Namespace) -> int:
    overrides = list(args.set or [])
    if getattr(args, "checkpoint", None):
        overrides.append(f"checkpoint.resume={args.checkpoint}")
    cfg = load_config(args.config, overrides)
    from scalefront.train import main_train

    summary = main_train(cfg)
    tps = summary["tokens_per_s"].get("median")
    if summary and int(os.environ.get("RANK", "0")) == 0:
        print(
            f"[done] steps={summary['steps']} final_loss={summary['final_train_loss']} "
            f"val={summary['final_val_loss']} median_tok/s={tps}"
        )
    return 0


def cmd_profile(args: argparse.Namespace) -> int:
    args.set = [*(args.set or []), "profile=true", "timing=breakdown"]
    return cmd_train(args)


def cmd_benchmark(args: argparse.Namespace) -> int:
    from pathlib import Path

    from scalefront.benchmark import aggregate, load_suite, run_suite

    spec = args.spec or f"configs/experiments/{args.suite}.yaml"
    if args.emit_args:  # used by scripts/slurm/multinode_variant.sbatch
        from scalefront.benchmark import variant_command

        suite = load_suite(spec)
        v = next(x for x in suite["variants"] if x["name"] == args.emit_args[0])
        cmd = variant_command(suite, v, Path(args.results) / suite["name"], int(args.emit_args[1]))
        print(" ".join(cmd[cmd.index("scalefront") + 1 :]))
        return 0
    if args.aggregate_only:
        suite = load_suite(spec)
        res = aggregate(Path(args.results) / suite["name"], suite)
    else:
        res = run_suite(spec, args.results, dry_run=args.dry_run, only=args.only, timeout=args.timeout)
    for name, v in res.get("variants", {}).items():
        tps = v.get("tokens_per_s", {}).get("median")
        extra = f" eff={v['scaling_efficiency']:.2f}" if "scaling_efficiency" in v else ""
        print(f"{name:>24}: ok {v['n_ok']}/{v['n_total']}  tok/s={tps and round(tps)}{extra}")
    return 0


def cmd_comm(args: argparse.Namespace) -> int:
    from pathlib import Path

    from scalefront.comm import run

    run(args.sizes_mb, args.ops, args.iters, args.warmup, args.dtype, Path(args.out) if args.out else None)
    return 0


def cmd_prepare_data(args: argparse.Namespace) -> int:
    from scalefront.data import prepare_dataset

    print(json.dumps(prepare_dataset(args.dataset, args.out, args.max_train_tokens), indent=1))
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    from scalefront.report import build_report

    print(f"[report] wrote {build_report(args.results, args.out)}")
    return 0


def cmd_slurm(args: argparse.Namespace) -> int:
    from scalefront.slurm import JobSpec, SlurmClient, render_sbatch

    client = SlurmClient(args.registry)
    if args.action in ("submit", "render"):
        spec = JobSpec.from_yaml(args.target)
        if args.action == "render":
            print(render_sbatch(spec))
            return 0
        res = client.submit(spec, dry_run=args.dry_run)
        print(f"[slurm] {'rendered' if args.dry_run else 'submitted job'} {res}")
    elif args.action == "status":
        print(json.dumps(client.status(args.target), indent=1))
    elif args.action == "cancel":
        client.cancel(args.target)
        print(f"[slurm] cancelled {args.target}")
    elif args.action == "logs":
        print(client.logs(args.target, args.tail))
    elif args.action == "diagnose":
        print(json.dumps(client.diagnose(args.target), indent=1))
    elif args.action == "list":
        for j in client.jobs():
            print(f"{j['job_id']:>10}  {j['name']:<24} {j['script']}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="scalefront", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("doctor", help="inspect hardware / software / scheduler environment")
    d.add_argument("--json", action="store_true")
    d.set_defaults(fn=cmd_doctor)

    for name in ("train", "resume"):
        t = sub.add_parser(
            name,
            help="train (launch under torchrun for ddp/fsdp)"
            if name == "train"
            else "resume training from a checkpoint directory (or 'auto')",
        )
        t.add_argument("--config", "-c", required=name == "train")
        if name == "resume":
            t.add_argument(
                "--checkpoint", required=True, help="checkpoint dir, or 'auto' with checkpoint.dir set"
            )
        t.add_argument(
            "--set",
            "-s",
            action="append",
            metavar="KEY=VALUE",
            help="dotted config override, e.g. -s model.n_layers=4 -s precision=bf16",
        )
        t.set_defaults(fn=cmd_train)

    pr = sub.add_parser("profile", help="train with torch.profiler + per-phase CUDA-event timing")
    pr.add_argument("--config", "-c", required=True)
    pr.add_argument("--set", "-s", action="append", metavar="KEY=VALUE")
    pr.set_defaults(fn=cmd_profile)

    b = sub.add_parser("benchmark", help="run a benchmark suite (one-variable ablations with repeats)")
    g = b.add_mutually_exclusive_group(required=True)
    g.add_argument("--suite", help="name of configs/experiments/<suite>.yaml")
    g.add_argument("--spec", help="path to a suite YAML")
    b.add_argument("--results", default="benchmarks/results")
    b.add_argument("--only", nargs="*", help="run only these variant names")
    b.add_argument("--dry-run", action="store_true", help="print commands without running")
    b.add_argument("--aggregate-only", action="store_true", help="re-aggregate existing raw results")
    b.add_argument("--timeout", type=int, default=3600, help="per-run timeout (s)")
    b.add_argument(
        "--emit-args", nargs=2, metavar=("VARIANT", "REP"), help="print scalefront args for one run"
    )
    b.set_defaults(fn=cmd_benchmark)

    cm = sub.add_parser("comm", help="collective bandwidth microbenchmark (run under torchrun)")
    cm.add_argument("--sizes-mb", type=float, nargs="+", default=[1, 4, 16, 64, 256, 1024])
    cm.add_argument(
        "--ops",
        nargs="+",
        default=["all_reduce", "all_gather", "reduce_scatter"],
        choices=["all_reduce", "all_gather", "reduce_scatter"],
    )
    cm.add_argument("--iters", type=int, default=20)
    cm.add_argument("--warmup", type=int, default=5)
    cm.add_argument("--dtype", default="bfloat16")
    cm.add_argument("--out", help="JSON output path (rank 0)")
    cm.set_defaults(fn=cmd_comm)

    dp = sub.add_parser("prepare-data", help="download + tokenize a public dataset to uint16 .bin files")
    dp.add_argument("--dataset", required=True, choices=["tinyshakespeare", "tinystories"])
    dp.add_argument("--out", required=True)
    dp.add_argument("--max-train-tokens", type=int, default=0, help="0 = all")
    dp.set_defaults(fn=cmd_prepare_data)

    r = sub.add_parser("report", help="build plots + static HTML report from raw benchmark results")
    r.add_argument("--results", default="benchmarks/results")
    r.add_argument("--out", default="benchmarks/reports")
    r.set_defaults(fn=cmd_report)

    sl = sub.add_parser("slurm", help="SLURM job orchestration")
    sl.add_argument("action", choices=["submit", "render", "status", "cancel", "logs", "diagnose", "list"])
    sl.add_argument("target", nargs="?", help="job YAML (submit/render) or job id")
    sl.add_argument("--registry", default=".scalefront/jobs.jsonl")
    sl.add_argument("--dry-run", action="store_true")
    sl.add_argument("--tail", type=int, default=50)
    sl.set_defaults(fn=cmd_slurm)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.fn(args)
    except ConfigError as e:
        print(f"[scalefront] configuration error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
