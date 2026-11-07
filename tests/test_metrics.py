import pytest

from scalefront.metrics import peak_tflops, scaling_efficiency, speedup, summarize
from scalefront.model import flops_per_token


def test_scaling_math():
    assert speedup(380.0, 100.0) == pytest.approx(3.8)
    assert scaling_efficiency(380.0, 100.0, 4) == pytest.approx(0.95)
    assert scaling_efficiency(100.0, 100.0, 1) == 1.0


def test_summarize():
    s = summarize([3.0, 1.0, 2.0, 10.0])
    assert s["n"] == 4 and s["median"] == 2.5 and s["min"] == 1.0 and s["max"] == 10.0
    assert summarize([])["n"] == 0
    assert summarize([5.0])["stdev"] == 0.0


def test_peak_lookup():
    assert peak_tflops("NVIDIA A100-PCIE-40GB", "bf16") == 312.0
    assert peak_tflops("NVIDIA L40S", "bf16") == pytest.approx(362.05)
    assert peak_tflops("Some GPU", "bf16") is None


def test_flops_per_token():
    from scalefront.config import ModelConfig

    c = ModelConfig(n_layers=2, d_model=64, seq_len=64)
    assert flops_per_token(c, 1000) == 6000 + 12 * 2 * 64 * 64
