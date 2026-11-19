"""Training loop shared by single-process, DDP and FSDP2 execution."""

from __future__ import annotations

import contextlib
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from scalefront import checkpoint as ckpt
from scalefront.config import ConfigError, TrainConfig, effective_batch
from scalefront.data import TrainStream, build_datasets, eval_batches
from scalefront.distributed import (
    DistEnv,
    all_gather_floats,
    all_reduce,
    broadcast_object,
    cleanup,
    init_distributed,
    wrap_model,
)
from scalefront.metrics import (
    CpuMeter,
    JsonlLogger,
    PhaseTimer,
    gpu_utilization,
    memory_stats,
    peak_tflops,
    run_metadata,
    summarize,
)
from scalefront.model import Transformer, count_parameters, flops_per_token
from scalefront.profiling import make_profiler


class InjectedFailure(RuntimeError):
    pass


def lr_lambda(cfg: TrainConfig):
    """Linear warmup to cfg.lr, cosine decay to cfg.min_lr at max_steps. Returns a multiplier of lr."""
    floor = cfg.min_lr / cfg.lr if cfg.lr > 0 else 0.0

    def f(step: int) -> float:
        if step < cfg.warmup_steps:
            return (step + 1) / cfg.warmup_steps
        progress = min(1.0, (step - cfg.warmup_steps) / max(1, cfg.max_steps - cfg.warmup_steps))
        return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * progress))

    return f


def build_optimizer(model: nn.Module, cfg: TrainConfig, device: torch.device) -> torch.optim.Optimizer:
    decay = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
    impl = cfg.optimizer_impl
    if impl == "auto":
        impl = "fused" if device.type == "cuda" else "foreach"
    kw: dict[str, Any] = {"fused": True} if impl == "fused" else {"foreach": impl == "foreach"}
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": cfg.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=cfg.lr,
        betas=(cfg.beta1, cfg.beta2),
        **kw,
    )


def _check_precision(cfg: TrainConfig, device: torch.device) -> torch.dtype | None:
    if cfg.precision == "fp32":
        return None
    if (
        cfg.precision == "bf16"
        and device.type == "cuda"
        and not torch.cuda.is_bf16_supported(including_emulation=False)
    ):
        raise ConfigError(f"bf16 requested but {torch.cuda.get_device_name(device)} lacks bf16 support")
    return torch.bfloat16 if cfg.precision == "bf16" else torch.float16


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)


def train(cfg: TrainConfig) -> dict[str, Any]:
    env = init_distributed(cfg)
    try:
        return Trainer(cfg, env).run()
    finally:
        cleanup()


class Trainer:
    def __init__(self, cfg: TrainConfig, env: DistEnv):
        self.cfg, self.env = cfg, env
        self.dev = env.device
        if cfg.device != "auto" and self.dev.type != cfg.device:
            raise ConfigError(f"config requests device={cfg.device} but the process runs on {self.dev}")
        if cfg.deterministic:
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
            torch.use_deterministic_algorithms(True, warn_only=True)
            torch.backends.cudnn.benchmark = False
        self.amp_dtype = _check_precision(cfg, self.dev)
        self.run_dir = cfg.run_dir
        if env.is_main:
            self.run_dir.mkdir(parents=True, exist_ok=True)
            (self.run_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=1))
        self.logger = JsonlLogger(self.run_dir / "metrics.jsonl" if env.is_main else None)

        # Identical seed on every rank -> identical init (required by FSDP, matches DDP's broadcast).
        seed_everything(cfg.seed)
        model = Transformer(cfg.model)
        self.n_params = count_parameters(model)
        self.n_params_nonemb = count_parameters(model, exclude_embedding=True)
        model.set_activation_checkpointing(cfg.activation_checkpointing)
        if cfg.compile:
            for block in model.blocks:
                block.compile()  # in-place: keeps parameter FQNs (checkpoint-compatible)
        self.model = wrap_model(model, cfg, env)
        self.opt = build_optimizer(self.model, cfg, self.dev)
        self.sched = torch.optim.lr_scheduler.LambdaLR(self.opt, lr_lambda(cfg))
        self.scaler = torch.amp.GradScaler(self.dev.type, enabled=cfg.precision == "fp16")
        seed_everything(cfg.seed + env.rank)  # per-rank stream for dropout etc.

        train_ds, val_ds = build_datasets(cfg)
        self.stream = TrainStream(train_ds, cfg, env.rank, env.world_size, self.dev)
        self.val_loader = eval_batches(val_ds, cfg, env.rank, env.world_size)
        if cfg.eval_interval and len(self.val_loader) == 0:
            raise ConfigError(
                f"validation set too small: {len(val_ds)} samples < world_size x micro_batch_size "  # type: ignore[arg-type]
                f"({env.world_size} x {cfg.micro_batch_size}); enlarge it or set eval_interval=0"
            )
        self._last_saved_step = -1
        self.batch = effective_batch(cfg, env.world_size)
        self.step, self.tokens_seen = 0, 0
        self.resumed_from: str | None = None
        self.target_hit: dict[str, Any] | None = None
        self.train_time_s = 0.0  # cumulative across restarts (excludes checkpoint I/O and eval)

    # ------------------------------------------------------------------ helpers
    def log(self, msg: str) -> None:
        if self.env.is_main:
            print(msg, flush=True)

    def autocast(self):
        if self.amp_dtype is None or self.cfg.strategy == "fsdp":  # FSDP casts via MixedPrecisionPolicy
            return contextlib.nullcontext()
        return torch.autocast(self.dev.type, dtype=self.amp_dtype)

    def sync(self) -> None:
        if self.dev.type == "cuda":
            torch.cuda.synchronize(self.dev)

    def trainer_state(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "tokens_seen": self.tokens_seen,
            "data": self.stream.state_dict(),
            "scheduler": self.sched.state_dict(),
            "scaler": self.scaler.state_dict(),
            "train_time_s": self.train_time_s,
            "target_hit": self.target_hit,
            "config": self.cfg.to_dict(),
        }

    def maybe_resume(self) -> None:
        c = self.cfg.checkpoint
        if not c.resume:
            return
        path: str | None = c.resume
        if c.resume == "auto":
            found = (
                ckpt.find_latest_valid(c.dir or "", checksums=c.verify_checksums, log=self.log)
                if self.env.is_main
                else None
            )
            path = broadcast_object(str(found) if found else None, self.env)
            if path is None:
                self.log("[resume] no valid checkpoint found; starting fresh")
                return
        assert path is not None
        state, info = ckpt.load(path, self.model, self.opt, self.env, checksums=c.verify_checksums)
        self.sched.load_state_dict(state["scheduler"])
        if state["scaler"] and self.scaler.is_enabled():  # empty when saved from an fp32/bf16 run
            self.scaler.load_state_dict(state["scaler"])
        self.stream.load_state_dict(state["data"])
        self.step, self.tokens_seen = state["step"], state["tokens_seen"]
        self.train_time_s, self.target_hit = state.get("train_time_s", 0.0), state.get("target_hit")
        self.resumed_from = path
        self._last_saved_step = self.step
        self.log(
            f"[resume] {path} at step {self.step} (read {info['read_s']:.2f}s, rng={info['rng_restored']})"
        )
        self.logger.log("resume", step=self.step, **info)

    def save(self) -> None:
        c = self.cfg.checkpoint
        if self.step == self._last_saved_step:
            return  # already published (e.g. resumed at max_steps, or time-stop on a ckpt step)
        self._last_saved_step = self.step
        info = ckpt.save(
            c.dir or "",
            self.step,
            self.model,
            self.opt,
            self.trainer_state(),
            self.env,
            checksums=c.verify_checksums,
            keep_last=c.keep_last,
        )
        self.log(f"[checkpoint] step {self.step}: {info['bytes'] / 2**20:.1f} MiB in {info['write_s']:.2f}s")
        self.logger.log("checkpoint", **info)

    @torch.no_grad()
    def evaluate(self) -> float:
        self.model.eval()
        total = torch.zeros((), device=self.dev)
        n = min(self.cfg.eval_batches, len(self.val_loader))
        for i, b in enumerate(self.val_loader):
            if i >= n:
                break
            b = b.to(self.dev, non_blocking=self.stream.non_blocking)
            with self.autocast():
                _, loss = self.model(b[:, :-1], b[:, 1:])
            total += loss.float()
        self.model.train()
        return all_reduce(total / max(n, 1), self.env).item()

    def maybe_fail(self) -> None:
        c = self.cfg
        restarted = int(os.environ.get("TORCHELASTIC_RESTART_COUNT", "0")) > 0
        if (
            c.fail_at_step
            and self.step == c.fail_at_step
            and self.env.rank == c.fail_rank
            and self.resumed_from is None
            and not restarted
        ):
            print(
                f"[fault-injection] rank {self.env.rank} failing after step {self.step} ({c.fail_mode})",
                flush=True,
            )
            if c.fail_mode == "exit":
                os._exit(17)  # hard crash: no cleanup, no Python finally blocks
            raise InjectedFailure(f"injected failure at step {self.step}")

    # ------------------------------------------------------------------ main loop
    def train_step(self, timer: PhaseTimer) -> tuple[torch.Tensor, torch.Tensor]:
        cfg, model = self.cfg, self.model
        loss_sum = torch.zeros((), device=self.dev)
        accum = cfg.grad_accum_steps
        for micro in range(accum):
            last = micro == accum - 1
            x, y = next(self.stream)  # times data_wait_host / h2d into `timer`
            sync_ctx: Any = contextlib.nullcontext()
            if cfg.strategy == "ddp" and cfg.ddp_no_sync_accum and not last:
                sync_ctx = model.no_sync()  # type: ignore[operator]
            elif cfg.strategy == "fsdp" and accum > 1:
                model.set_requires_gradient_sync(last or cfg.fsdp_sync_grads_during_accum)  # type: ignore[operator]
            with sync_ctx:
                with timer.phase("forward"), self.autocast():
                    _, loss = model(x, y)
                # Every micro-batch has the same token count (fixed-length blocks, drop_last), so
                # dividing by `accum` gives exactly the mean over the global batch.
                with timer.phase("backward"):
                    self.scaler.scale(loss / accum).backward()
            loss_sum += loss.detach().float()
        with timer.phase("optimizer"):
            self.scaler.unscale_(self.opt)
            gnorm = nn.utils.clip_grad_norm_(
                model.parameters(), cfg.grad_clip if cfg.grad_clip > 0 else math.inf
            )
            if hasattr(gnorm, "full_tensor"):
                gnorm = gnorm.full_tensor()  # FSDP2 returns a DTensor
            self.scaler.step(self.opt)
            self.scaler.update()
            self.opt.zero_grad(set_to_none=True)
            self.sched.step()
        return loss_sum / accum, gnorm.detach()

    def run(self) -> dict[str, Any]:
        cfg, env = self.cfg, self.env
        self.maybe_resume()
        meta = run_metadata() if env.is_main else {}
        self.logger.log(
            "run_start",
            config=cfg.to_dict(),
            meta=meta,
            world_size=env.world_size,
            num_nodes=env.num_nodes,
            backend=env.backend,
            device=str(self.dev),
            precision=cfg.precision,
            n_params=self.n_params,
            start_step=self.step,
            **self.batch,
        )
        self.log(
            f"[scalefront] {cfg.strategy} world={env.world_size} nodes={env.num_nodes} "
            f"backend={env.backend} device={self.dev} precision={cfg.precision} "
            f"params={self.n_params / 1e6:.2f}M global_batch={self.batch['global_batch_samples']}x"
            f"{cfg.model.seq_len} tokens"
        )
        try:
            return self._loop(meta)
        except torch.cuda.OutOfMemoryError:
            summary = {
                "status": "oom",
                "rank": env.rank,
                "step": self.step,
                "peak_mem_gib": torch.cuda.max_memory_allocated(self.dev) / 2**30,
            }
            self.run_dir.mkdir(parents=True, exist_ok=True)
            (self.run_dir / f"summary_oom_rank{env.rank}.json").write_text(json.dumps(summary))
            print(f"[oom] rank {env.rank} out of memory at step {self.step}", flush=True)
            if env.is_distributed:
                os._exit(3)  # peers may block in pending collectives; let torchrun tear the group down
            raise
        finally:
            self.logger.close()

    def _loop(self, meta: dict[str, Any]) -> dict[str, Any]:
        cfg, env, dev = self.cfg, self.env, self.dev
        timer = PhaseTimer(dev, enabled=cfg.timing == "breakdown")
        self.stream.timer = timer
        cpu = CpuMeter()
        flops_tok = flops_per_token(cfg.model, self.n_params_nonemb)
        peak = peak_tflops(torch.cuda.get_device_name(dev), cfg.precision) if dev.type == "cuda" else None
        intervals: list[dict[str, float]] = []
        last_val: float | None = None
        loss_acc = torch.zeros((), device=dev)
        phase_acc: dict[str, float] = {}
        steps_in_interval = 0
        self.sync()
        t_interval = time.perf_counter()  # throughput interval start (pauses shifted out)
        t_mark = t_interval  # last point credited to train_time_s
        wall_start = t_interval
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)

        prof = (
            make_profiler(self.run_dir, env.rank, cfg.profile_wait, cfg.profile_warmup, cfg.profile_active)
            if cfg.profile
            else None
        )
        if prof:
            prof.start()
        while self.step < cfg.max_steps:
            self.maybe_fail()
            loss, gnorm = self.train_step(timer)
            self.step += 1
            if prof:
                prof.step()
            self.tokens_seen += self.batch["global_batch_tokens"]
            loss_acc += loss
            steps_in_interval += 1
            for k, v in timer.collect().items():
                phase_acc[k] = phase_acc.get(k, 0.0) + v

            at_log = self.step % cfg.log_interval == 0 or self.step == cfg.max_steps
            if at_log:
                mean_loss = all_reduce(loss_acc / steps_in_interval, env).item()  # also syncs the stream
                self.sync()
                now = time.perf_counter()
                dt = now - t_interval
                self.train_time_s += now - t_mark
                t_mark = now
                per_rank = all_gather_floats(
                    [
                        phase_acc.get("data_wait_host", 0.0),
                        phase_acc.get("forward", 0.0) + phase_acc.get("backward", 0.0),
                        memory_stats(dev).get("mem_peak_allocated_gib", 0.0),
                    ],
                    env,
                )
                tokens = steps_in_interval * self.batch["global_batch_tokens"]
                compute = [r[1] for r in per_rank]
                rec: dict[str, Any] = {
                    "step": self.step,
                    "loss": mean_loss,
                    "lr": self.sched.get_last_lr()[0],
                    "grad_norm": gnorm.item(),
                    "tokens_seen": self.tokens_seen,
                    "interval_s": dt,
                    "step_time_s": dt / steps_in_interval,
                    "tokens_per_s": tokens / dt,
                    "samples_per_s": steps_in_interval * self.batch["global_batch_samples"] / dt,
                    "cpu_util_pct": cpu.read(),
                    "gpu_util_pct": gpu_utilization(dev),
                    "phases_s_per_step": {k: v / steps_in_interval for k, v in phase_acc.items()},
                    "data_wait_s_per_rank": [r[0] / steps_in_interval for r in per_rank],
                    "peak_mem_gib_per_rank": [r[2] for r in per_rank],
                    "rank_compute_imbalance": (max(compute) / (sum(compute) / len(compute)))
                    if cfg.timing == "breakdown" and sum(compute) > 0
                    else None,
                    **memory_stats(dev),
                }
                if peak:
                    rec["mfu_est"] = rec["tokens_per_s"] * flops_tok / (env.world_size * peak * 1e12)
                intervals.append(rec)
                self.logger.log("train", **rec)
                self.log(
                    f"step {self.step:6d} | loss {mean_loss:.4f} | lr {rec['lr']:.2e} | "
                    f"gnorm {rec['grad_norm']:.3f} | {rec['tokens_per_s']:,.0f} tok/s | "
                    f"{rec['step_time_s'] * 1e3:.1f} ms/step"
                    + (f" | peak {rec['mem_peak_allocated_gib']:.2f} GiB" if dev.type == "cuda" else "")
                )
                if math.isnan(mean_loss) or math.isinf(mean_loss):
                    raise FloatingPointError(f"non-finite loss {mean_loss} at step {self.step}")
                loss_acc.zero_()
                phase_acc, steps_in_interval = {}, 0

            # Eval / checkpoint time is excluded from throughput intervals and train_time_s.
            do_eval = bool(cfg.eval_interval) and (
                self.step % cfg.eval_interval == 0 or self.step == cfg.max_steps
            )
            do_ckpt = bool(cfg.checkpoint.interval) and self.step % cfg.checkpoint.interval == 0
            do_ckpt = do_ckpt and self.step < cfg.max_steps
            paused = do_eval or do_ckpt
            if paused and not at_log:
                self.sync()  # queued training work belongs to the interval, not to the pause
                now = time.perf_counter()
                self.train_time_s += now - t_mark
                t_mark = now
            p0 = time.perf_counter()
            if do_eval:
                last_val = self.evaluate()
                self.logger.log(
                    "eval",
                    step=self.step,
                    val_loss=last_val,
                    val_ppl=math.exp(min(last_val, 30)),
                    tokens_seen=self.tokens_seen,
                    train_time_s=self.train_time_s,
                )
                self.log(
                    f"[eval] step {self.step} val_loss {last_val:.4f} ppl {math.exp(min(last_val, 30)):.2f}"
                )
                if cfg.target_val_loss > 0 and self.target_hit is None and last_val <= cfg.target_val_loss:
                    self.target_hit = {
                        "step": self.step,
                        "tokens": self.tokens_seen,
                        "train_time_s": self.train_time_s,
                        "val_loss": last_val,
                    }
                    self.logger.log("target_reached", **self.target_hit)
            if do_ckpt:
                self.save()
            if cfg.max_time_s and at_log:
                over = torch.tensor([float(time.perf_counter() - wall_start > cfg.max_time_s)], device=dev)
                if all_reduce(over, env, "max").item() > 0:
                    self.log(f"[stop] max_time_s reached at step {self.step}")
                    break
            if at_log:
                t_interval = time.perf_counter()
            elif paused:
                t_interval += time.perf_counter() - p0
            if paused:
                t_mark = time.perf_counter()

        if prof:
            prof.stop()
        if cfg.checkpoint.dir and cfg.checkpoint.save_final:
            self.save()
        return self._summarize(intervals, last_val, meta, flops_tok, peak)

    def _summarize(self, intervals, last_val, meta, flops_tok, peak) -> dict[str, Any]:
        cfg, env = self.cfg, self.env
        steady = intervals[cfg.warmup_log_intervals :] or intervals
        tps = [r["tokens_per_s"] for r in steady]
        summary: dict[str, Any] = {
            "status": "ok",
            "run_name": cfg.run_name,
            "strategy": cfg.strategy,
            "precision": cfg.precision,
            "world_size": env.world_size,
            "num_nodes": env.num_nodes,
            "backend": env.backend,
            "device": torch.cuda.get_device_name(self.dev) if self.dev.type == "cuda" else "cpu",
            "n_params": self.n_params,
            "flops_per_token": flops_tok,
            "peak_tflops_per_device": peak,
            **self.batch,
            "micro_batch_size": cfg.micro_batch_size,
            "grad_accum_steps": cfg.grad_accum_steps,
            "seq_len": cfg.model.seq_len,
            "activation_checkpointing": cfg.activation_checkpointing,
            "compile": cfg.compile,
            "steps": self.step,
            "tokens_seen": self.tokens_seen,
            "final_train_loss": intervals[-1]["loss"] if intervals else None,
            "final_val_loss": last_val,
            "tokens_per_s": summarize(tps),
            "step_time_s": summarize([r["step_time_s"] for r in steady]),
            "peak_mem_allocated_gib": max((max(r["peak_mem_gib_per_rank"]) for r in intervals), default=None),
            "peak_mem_reserved_gib": max(
                (r.get("mem_peak_reserved_gib", 0.0) for r in intervals), default=None
            ),
            "mfu_est": summarize([r["mfu_est"] for r in steady if "mfu_est" in r]),
            "phases_s_per_step": {
                k: summarize([r["phases_s_per_step"].get(k, 0.0) for r in steady])
                for k in (steady[-1]["phases_s_per_step"] if steady else {})
            },
            "train_time_s": self.train_time_s,
            "target_val_loss": cfg.target_val_loss or None,
            "target_hit": self.target_hit,
            "resumed_from": self.resumed_from,
            "meta": meta,
        }
        if env.is_main:
            (self.run_dir / "summary.json").write_text(json.dumps(summary, indent=1))
        self.logger.log("run_end", **{k: v for k, v in summary.items() if k != "meta"})
        return summary


def main_train(cfg: TrainConfig) -> dict[str, Any]:
    """Entry for CLI; ensures the run dir exists before workers log."""
    Path(cfg.out_dir).mkdir(parents=True, exist_ok=True)
    return train(cfg)
