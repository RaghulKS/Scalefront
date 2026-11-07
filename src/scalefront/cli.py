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
