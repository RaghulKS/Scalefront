"""Typed experiment configuration: YAML -> dataclasses, dotted CLI overrides, validation.

Validation rejects settings that would silently produce misleading experiments (e.g. NCCL on CPU,
FP16 under FSDP without a sharded scaler, persistent workers with zero workers).
"""

from __future__ import annotations

import dataclasses
import types
import typing
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml


class ConfigError(ValueError):
    pass


@dataclass
class ModelConfig:
    vocab_size: int = 512
    seq_len: int = 64
    d_model: int = 64
    n_layers: int = 2
    n_heads: int = 4
    ffn_hidden: int = 0  # 0 -> SwiGLU default: 8/3 * d_model rounded up to a multiple of 64
    dropout: float = 0.0
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5


# Presets are sized for the hardware actually available (A100-40GB / L40S-48GB on Amarel).
MODEL_PRESETS: dict[str, dict[str, Any]] = {
    "tiny": dict(vocab_size=512, seq_len=64, d_model=64, n_layers=2, n_heads=4),  # CPU smoke tests
    "small": dict(vocab_size=50304, seq_len=512, d_model=512, n_layers=8, n_heads=8),  # 77.2M
    "medium": dict(vocab_size=50304, seq_len=1024, d_model=1024, n_layers=16, n_heads=16),  # 305.4M
    "large": dict(vocab_size=50304, seq_len=1024, d_model=2048, n_layers=24, n_heads=16),  # 1.42B
    # 2.78B: 16 B/param of fp32 weights+grads+Adam = 44.5 GB > one 40 GB A100 under DDP; fits sharded by FSDP.
    "xl": dict(vocab_size=50304, seq_len=1024, d_model=2560, n_layers=32, n_heads=20),
}


@dataclass
class DataConfig:
    kind: Literal["synthetic", "tokens"] = "synthetic"
    path: str | None = None  # directory with train.bin / val.bin (uint16 GPT-2 tokens) for kind=tokens
    synthetic_train_samples: int = 4096
    synthetic_val_samples: int = 256
    shuffle: bool = True
    num_workers: int = 0
    pin_memory: bool = False
    persistent_workers: bool = False
    prefetch_factor: int = 2  # DataLoader batches prefetched per worker (only with num_workers > 0)
    non_blocking: bool = True  # async H2D copies (effective only from pinned memory)
    cuda_prefetch: bool = False  # copy batch N+1 on a side CUDA stream while batch N computes


@dataclass
class CheckpointConfig:
    dir: str | None = None
    interval: int = 0  # optimizer steps; 0 disables periodic saves
    keep_last: int = 3
    save_final: bool = True
    resume: str | None = None  # None | "auto" (latest valid in dir) | explicit checkpoint path
    verify_checksums: bool = True


@dataclass
class TrainConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)

    run_name: str = "run"
    out_dir: str = "runs"
    seed: int = 1234
    deterministic: bool = False

    # execution
    strategy: Literal["single", "ddp", "fsdp"] = "single"
    device: Literal["auto", "cpu", "cuda"] = "auto"
    backend: Literal["auto", "nccl", "gloo"] = "auto"
    dist_timeout_s: int = 600
    precision: Literal["fp32", "bf16", "fp16"] = "fp32"
    compile: bool = False
    activation_checkpointing: bool = False

    # batch / schedule
    micro_batch_size: int = 8
    grad_accum_steps: int = 1
    max_steps: int = 100
    max_time_s: float = 0.0  # 0 = unlimited; stops at an optimizer-step boundary
    lr: float = 3e-4
    min_lr: float = 3e-5
    warmup_steps: int = 10
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    optimizer_impl: Literal["auto", "fused", "foreach", "forloop"] = "auto"

    # distributed knobs
    ddp_bucket_cap_mb: int = 25
    ddp_no_sync_accum: bool = True  # skip gradient all-reduce on non-final micro-steps
    ddp_bf16_grad_comm: bool = False  # all-reduce gradients in bf16 (halves bytes; lossy)
    fsdp_reshard_after_forward: bool = True
    fsdp_sync_grads_during_accum: bool = False  # True = reduce-scatter every micro-step (less memory)
    fsdp_explicit_prefetch: int = 0  # 0 = FSDP2 implicit prefetch; N = explicitly prefetch N blocks

    # evaluation / logging / instrumentation
    eval_interval: int = 50
    eval_batches: int = 8  # validation set = first eval_batches x micro_batch_size sequences (any world size)
    target_val_loss: float = 0.0  # >0: record time/tokens/steps to first reach this val loss
    log_interval: int = 10
    warmup_log_intervals: int = 1  # first N log intervals excluded from throughput summary
    timing: Literal["basic", "breakdown"] = "basic"
    profile: bool = False  # torch.profiler trace + comm/compute overlap analysis (perturbs timing)
    profile_wait: int = 5
    profile_warmup: int = 2
    profile_active: int = 4

    # fault injection (tests / recovery experiments)
    fail_at_step: int = 0
    fail_rank: int = 0
    fail_mode: Literal["exception", "exit"] = "exit"

    @property
    def run_dir(self) -> Path:
        return Path(self.out_dir) / self.run_name

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------- loading / overrides


def _coerce(tp: Any, value: Any, where: str) -> Any:
    origin = typing.get_origin(tp)
    if dataclasses.is_dataclass(tp):
        if not isinstance(value, dict):
            raise ConfigError(f"{where}: expected mapping")
        return _from_dict(tp, value, where)  # type: ignore[arg-type]
    if origin is Literal:
        if value not in typing.get_args(tp):
            raise ConfigError(f"{where}: {value!r} not in {typing.get_args(tp)}")
        return value
    if origin in (typing.Union, types.UnionType):
        args = [a for a in typing.get_args(tp) if a is not type(None)]
        if value is None:
            return None
        return _coerce(args[0], value, where)
    if tp is float and isinstance(value, (int, str)) and not isinstance(value, bool):
        try:
            return float(value)  # YAML 1.1 parses "3e-4" (no dot) as a string
        except ValueError:
            raise ConfigError(f"{where}: expected float, got {value!r}") from None
    if tp in (int, float, str, bool) and not isinstance(value, tp):
        raise ConfigError(f"{where}: expected {tp.__name__}, got {value!r}")
    if tp is int and isinstance(value, bool):
        raise ConfigError(f"{where}: expected int, got bool")
    return value


def _from_dict(cls: type, data: dict[str, Any], where: str = "") -> Any:
    hints = typing.get_type_hints(cls)
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = set(data) - names
    if unknown:
        raise ConfigError(f"unknown key(s) {sorted(unknown)} in {where or 'config'}")
    kwargs = {k: _coerce(hints[k], v, f"{where}{k}") for k, v in data.items()}
    return cls(**kwargs)


def _set_dotted(d: dict[str, Any], dotted: str, value: Any) -> None:
    keys = dotted.split(".")
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    d[keys[-1]] = value


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> TrainConfig:
    raw: dict[str, Any] = {}
    if path is not None:
        raw = yaml.safe_load(Path(path).read_text()) or {}
    if isinstance(raw.get("model"), str):
        raw["model"] = {"preset": raw["model"]}
    for ov in overrides or []:
        if "=" not in ov:
            raise ConfigError(f"override must be key=value, got {ov!r}")
        k, v = ov.split("=", 1)
        if k.strip() == "model":
            k = "model.preset"  # `-s model=small` selects a preset
        _set_dotted(raw, k.strip(), yaml.safe_load(v))
    model_raw = dict(raw.get("model", {}))
    if "preset" in model_raw:
        preset = model_raw.pop("preset")
        if preset not in MODEL_PRESETS:
            raise ConfigError(f"unknown model preset {preset!r}; choose from {list(MODEL_PRESETS)}")
        model_raw = {**MODEL_PRESETS[preset], **model_raw}
    raw["model"] = model_raw
    cfg = _from_dict(TrainConfig, raw)
    validate(cfg)
    return cfg


def validate(cfg: TrainConfig) -> None:
    m, d = cfg.model, cfg.data
    errs: list[str] = []
    if m.d_model % m.n_heads:
        errs.append("model.d_model must be divisible by model.n_heads")
    elif (m.d_model // m.n_heads) % 2:
        errs.append("head_dim must be even for rotary embeddings")
    for name in ("vocab_size", "seq_len", "d_model", "n_layers", "n_heads"):
        if getattr(m, name) <= 0:
            errs.append(f"model.{name} must be positive")
    if not 0.0 <= m.dropout < 1.0:
        errs.append("model.dropout must be in [0, 1)")
    if d.kind == "tokens" and not d.path:
        errs.append("data.path is required when data.kind == 'tokens'")
    if d.kind == "tokens" and m.vocab_size < 50257:
        errs.append("GPT-2 tokenized data needs model.vocab_size >= 50257")
    if d.persistent_workers and d.num_workers == 0:
        errs.append("data.persistent_workers requires data.num_workers > 0")
    if d.cuda_prefetch and not d.pin_memory:
        errs.append("data.cuda_prefetch requires data.pin_memory (async copies need pinned memory)")
    if cfg.micro_batch_size <= 0 or cfg.grad_accum_steps <= 0 or cfg.max_steps <= 0:
        errs.append("micro_batch_size, grad_accum_steps and max_steps must be positive")
    if cfg.warmup_steps >= cfg.max_steps and cfg.max_steps > 1:
        errs.append("warmup_steps must be < max_steps")
    if cfg.log_interval <= 0 or cfg.eval_interval < 0 or cfg.eval_batches <= 0:
        errs.append("log_interval and eval_batches must be positive; eval_interval >= 0")
    if cfg.min_lr > cfg.lr:
        errs.append("min_lr must be <= lr")
    if cfg.strategy == "fsdp" and cfg.precision == "fp16":
        errs.append("fp16 + fsdp is unsupported (needs a sharded grad scaler); use bf16")
    if cfg.device == "cpu" and cfg.backend == "nccl":
        errs.append("backend nccl requires CUDA devices")
    if cfg.ddp_bf16_grad_comm and (cfg.strategy != "ddp" or cfg.device == "cpu" or cfg.backend == "gloo"):
        errs.append("ddp_bf16_grad_comm needs strategy=ddp on CUDA/NCCL")
    if cfg.device == "cpu" and (d.cuda_prefetch or d.pin_memory):
        errs.append("pin_memory/cuda_prefetch are CUDA-only")
    if cfg.checkpoint.interval and not cfg.checkpoint.dir:
        errs.append("checkpoint.interval requires checkpoint.dir")
    if cfg.checkpoint.resume == "auto" and not cfg.checkpoint.dir:
        errs.append("checkpoint.resume=auto requires checkpoint.dir")
    if cfg.fail_at_step < 0:
        errs.append("fail_at_step must be >= 0")
    if errs:
        raise ConfigError("invalid config:\n  - " + "\n  - ".join(errs))


def effective_batch(cfg: TrainConfig, world_size: int) -> dict[str, int]:
    """Global batch accounting: samples/tokens consumed per optimizer step across all ranks."""
    samples = cfg.micro_batch_size * cfg.grad_accum_steps * world_size
    return {"global_batch_samples": samples, "global_batch_tokens": samples * cfg.model.seq_len}
