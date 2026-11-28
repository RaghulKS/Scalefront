import pytest

from scalefront.config import MODEL_PRESETS, ConfigError, effective_batch, load_config


def test_defaults_valid():
    cfg = load_config()
    assert cfg.strategy == "single" and cfg.model.n_layers == 2


@pytest.mark.parametrize("preset", list(MODEL_PRESETS))
def test_presets_load(preset):
    cfg = load_config(None, [f"model.preset={preset}"])
    assert cfg.model.d_model == MODEL_PRESETS[preset]["d_model"]


def test_preset_with_override(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("model: {preset: small, n_layers: 3}\nprecision: bf16\nlr: 6e-4\n")
    cfg = load_config(p, ["micro_batch_size=2"])
    assert (cfg.model.n_layers, cfg.model.d_model, cfg.precision) == (3, 512, "bf16")
    assert cfg.lr == pytest.approx(6e-4) and cfg.micro_batch_size == 2


@pytest.mark.parametrize(
    "override,msg",
    [
        ("model.n_heads=3", "divisible"),
        ("precision=fp8", "not in"),
        ("bogus=1", "unknown key"),
        ("data.persistent_workers=true", "persistent_workers"),
        ("data.cuda_prefetch=true", "pin_memory"),
        ("micro_batch_size=abc", "expected int"),
        ("warmup_steps=500", "warmup_steps"),
        ("checkpoint.interval=5", "checkpoint.dir"),
        ("device=cpu", None),
        ("ddp_bf16_grad_comm=true", "ddp_bf16_grad_comm"),
    ],
)
def test_validation(override, msg):
    if msg is None:
        load_config(None, [override])
        return
    with pytest.raises(ConfigError, match=msg):
        load_config(None, [override])


def test_fsdp_fp16_rejected():
    with pytest.raises(ConfigError, match="fp16"):
        load_config(None, ["strategy=fsdp", "precision=fp16"])


def test_nccl_on_cpu_rejected():
    with pytest.raises(ConfigError, match="nccl"):
        load_config(None, ["device=cpu", "backend=nccl"])


def test_effective_batch():
    cfg = load_config(None, ["micro_batch_size=4", "grad_accum_steps=8", "model.seq_len=128"])
    assert effective_batch(cfg, 4) == {"global_batch_samples": 128, "global_batch_tokens": 128 * 128}


def test_log_interval_and_model_string_override():
    with pytest.raises(ConfigError, match="log_interval"):
        load_config(None, ["log_interval=0"])
    assert load_config(None, ["model=small"]).model.d_model == 512
