import math

import pytest
import torch
import torch.nn.functional as F

from scalefront.config import MODEL_PRESETS, ModelConfig
from scalefront.model import Transformer, apply_rope, count_parameters, ffn_hidden_dim, rope_tables


@pytest.fixture
def cfg():
    return ModelConfig(vocab_size=97, seq_len=16, d_model=32, n_layers=2, n_heads=4)


def make(cfg, seed=0):
    torch.manual_seed(seed)
    return Transformer(cfg)


def test_shapes_and_loss(cfg):
    m = make(cfg)
    x = torch.randint(0, cfg.vocab_size, (3, 16))
    y = torch.randint(0, cfg.vocab_size, (3, 16))
    logits, loss = m(x, y)
    assert logits.shape == (3, 16, cfg.vocab_size)
    ref = F.cross_entropy(logits.reshape(-1, cfg.vocab_size), y.reshape(-1))
    torch.testing.assert_close(loss, ref)
    # Fresh init should be near uniform: loss ~ ln(V)
    assert abs(loss.item() - math.log(cfg.vocab_size)) < 0.5


def test_causal_mask(cfg):
    m = make(cfg).eval()
    x = torch.randint(0, cfg.vocab_size, (1, 16))
    x2 = x.clone()
    x2[0, 10:] = (x2[0, 10:] + 1) % cfg.vocab_size  # change only the future
    l1, _ = m(x)
    l2, _ = m(x2)
    torch.testing.assert_close(l1[0, :10], l2[0, :10])
    assert not torch.allclose(l1[0, 10:], l2[0, 10:])


def test_gradients_flow_to_all_params(cfg):
    m = make(cfg)
    _, loss = m(torch.randint(0, 97, (2, 16)), torch.randint(0, 97, (2, 16)))
    loss.backward()
    for name, p in m.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0, name


def test_deterministic_init(cfg):
    a, b, c = make(cfg, 1), make(cfg, 1), make(cfg, 2)
    for (k, pa), pb in zip(a.state_dict().items(), b.state_dict().values(), strict=True):
        assert torch.equal(pa, pb), k
    assert not torch.equal(a.lm_head.weight, c.lm_head.weight)


def test_residual_init_scaled(cfg):
    m = make(cfg)
    std_resid = m.blocks[0].attn.proj.weight.std().item()
    std_other = m.blocks[0].attn.qkv.weight.std().item()
    assert std_resid == pytest.approx(0.02 / math.sqrt(2 * cfg.n_layers), rel=0.2)
    assert std_other == pytest.approx(0.02, rel=0.2)


def test_activation_checkpointing_same_grads(cfg):
    x, y = torch.randint(0, 97, (2, 16)), torch.randint(0, 97, (2, 16))
    grads = []
    for ac in (False, True):
        m = make(cfg)
        m.set_activation_checkpointing(ac)
        _, loss = m(x, y)
        loss.backward()
        grads.append({k: p.grad.clone() for k, p in m.named_parameters()})
    for k in grads[0]:
        torch.testing.assert_close(grads[0][k], grads[1][k], atol=1e-6, rtol=1e-5)


def test_rope_preserves_norm_and_relative_position():
    cos, sin = rope_tables(8, 4, 10000.0)
    q = torch.randn(1, 1, 8, 4)
    rq = apply_rope(q, cos, sin)
    torch.testing.assert_close(rq.norm(dim=-1), q.norm(dim=-1))
    # <R_m q, R_n k> depends only on m - n
    v = torch.randn(4)
    same = torch.stack([v] * 8).view(1, 1, 8, 4)
    r = apply_rope(same, cos, sin)[0, 0]
    torch.testing.assert_close(r[2] @ r[0], r[5] @ r[3])


def param_formula(c: ModelConfig) -> int:
    h = ffn_hidden_dim(c)
    per_block = 4 * c.d_model**2 + 3 * c.d_model * h + 2 * c.d_model
    return 2 * c.vocab_size * c.d_model + c.n_layers * per_block + c.d_model


@pytest.mark.parametrize("preset", ["tiny", "small"])
def test_param_count_matches_formula(preset):
    c = ModelConfig(**MODEL_PRESETS[preset])
    assert count_parameters(Transformer(c)) == param_formula(c)


def test_param_count_large_presets_formula():
    # Large presets are not instantiated in unit tests (memory); check the documented sizes.
    sizes = {p: param_formula(ModelConfig(**MODEL_PRESETS[p])) for p in MODEL_PRESETS}
    assert 70e6 < sizes["small"] < 85e6
    assert 290e6 < sizes["medium"] < 320e6
    assert 1.3e9 < sizes["large"] < 1.6e9


def test_seq_len_guard(cfg):
    with pytest.raises(ValueError, match="exceeds"):
        make(cfg)(torch.zeros(1, 17, dtype=torch.long))
