from types import SimpleNamespace

import pytest
import torch
from transformers import AutoConfig, AutoModelForCausalLM

from devinterp.slt.weight_restrictions import create_param_masks


@pytest.mark.parametrize("model_type", ["qwen3", "gemma2"])
def test_head_and_group_masks_with_explicit_head_dim(model_type: str) -> None:
    """Models where head_dim != hidden_size // num_attention_heads slice KV heads properly."""
    d_model, n_heads, n_kv, head_dim = 32, 4, 2, 16
    cfg = AutoConfig.for_model(
        model_type,
        hidden_size=d_model,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=n_heads,
        num_key_value_heads=n_kv,
        head_dim=head_dim,
        vocab_size=64,
    )
    model = AutoModelForCausalLM.from_config(cfg)

    m_h0 = create_param_masks(model, "l0h0")
    m_h1 = create_param_masks(model, "l0h1")
    m_h2 = create_param_masks(model, "l0h2")
    m_g0 = create_param_masks(model, "l0g0")

    q_key = "model.layers.0.self_attn.q_proj.weight"
    k_key = "model.layers.0.self_attn.k_proj.weight"
    v_key = "model.layers.0.self_attn.v_proj.weight"
    o_key = "model.layers.0.self_attn.o_proj.weight"

    assert m_h0[q_key].sum().item() == head_dim * d_model
    assert m_h0[k_key].sum().item() == head_dim * d_model
    assert m_h0[v_key].sum().item() == head_dim * d_model
    assert m_h0[o_key].sum().item() == head_dim * d_model

    # Heads 0 and 1 share KV head 0; head 2 uses KV head 1.
    assert torch.equal(m_h0[k_key], m_h1[k_key])
    assert torch.equal(m_h0[v_key], m_h1[v_key])
    assert not (m_h0[k_key] & m_h2[k_key]).any()
    assert not (m_h0[q_key] & m_h1[q_key]).any()

    # Group 0 covers Q heads 0 and 1 plus KV head 0.
    assert torch.equal(m_g0[q_key], m_h0[q_key] | m_h1[q_key])
    assert torch.equal(m_g0[k_key], m_h0[k_key])


def test_heterogeneous_per_layer_head_dim() -> None:
    """Heterogeneous configs with per_layer_config resolve head_dim and n_kv per layer."""

    class FakeHeterogeneousModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(
                model_type="gemma4_text",
                hidden_size=32,
                num_attention_heads=4,
                per_layer_config=[
                    SimpleNamespace(num_attention_heads=4, num_key_value_heads=2, head_dim=16),
                    SimpleNamespace(num_attention_heads=4, num_key_value_heads=1, head_dim=32),
                ],
            )
            self.model = torch.nn.Module()
            self.model.layers = torch.nn.ModuleList([torch.nn.Module(), torch.nn.Module()])
            for idx, (n_kv, hd) in enumerate([(2, 16), (1, 32)]):
                attn = torch.nn.Module()
                attn.q_proj = torch.nn.Linear(32, 4 * hd, bias=False)
                attn.k_proj = torch.nn.Linear(32, n_kv * hd, bias=False)
                attn.v_proj = torch.nn.Linear(32, n_kv * hd, bias=False)
                attn.o_proj = torch.nn.Linear(4 * hd, 32, bias=False)
                self.model.layers[idx].self_attn = attn

    model = FakeHeterogeneousModel()
    m0 = create_param_masks(model, "l0h0")
    m1 = create_param_masks(model, "l1h0")
    assert m0["model.layers.0.self_attn.k_proj.weight"].sum().item() == 16 * 32
    assert m1["model.layers.1.self_attn.k_proj.weight"].sum().item() == 32 * 32


def test_fused_concat_qkv_with_explicit_head_dim() -> None:
    """Fused concat QKV models use config.head_dim rather than d_model // n_heads."""
    d_model, n_heads, n_kv, head_dim = 32, 4, 2, 16

    class FakePhi3(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(
                model_type="phi3",
                hidden_size=d_model,
                num_attention_heads=n_heads,
                num_key_value_heads=n_kv,
                head_dim=head_dim,
            )
            self.model = torch.nn.Module()
            layer = torch.nn.Module()
            layer.self_attn = torch.nn.Module()
            layer.self_attn.qkv_proj = torch.nn.Linear(
                d_model, (n_heads + 2 * n_kv) * head_dim, bias=False
            )
            layer.self_attn.o_proj = torch.nn.Linear(n_heads * head_dim, d_model, bias=False)
            self.model.layers = torch.nn.ModuleList([layer])

    model = FakePhi3()
    m0 = create_param_masks(model, "l0h0")
    m1 = create_param_masks(model, "l0h1")
    qkv0 = m0["model.layers.0.self_attn.qkv_proj.weight"]
    qkv1 = m1["model.layers.0.self_attn.qkv_proj.weight"]
    # Each head gets 1 Q head + 1 K head + 1 V head = 3 * head_dim rows.
    assert qkv0.sum().item() == 3 * head_dim * d_model
    # Q rows are disjoint; K and V rows are identical for heads 0 and 1.
    q_size = n_heads * head_dim
    assert not (qkv0[:q_size] & qkv1[:q_size]).any()
    assert torch.equal(qkv0[q_size:], qkv1[q_size:])


def test_transformer_lens_gqa_no_axis_size_collision() -> None:
    """When n_heads == n_kv * d_head in TransformerLens, W_Q and W_O still mask 1 head."""

    class FakeTLGQA(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.cfg = SimpleNamespace(
                n_heads=8,
                d_model=64,
                n_key_value_heads=1,
                d_head=8,
            )
            block = torch.nn.Module()
            block.attn = torch.nn.Module()
            block.attn.W_Q = torch.nn.Parameter(torch.zeros(8, 64, 8))
            block.attn._W_K = torch.nn.Parameter(torch.zeros(1, 64, 8))
            block.attn._W_V = torch.nn.Parameter(torch.zeros(1, 64, 8))
            block.attn.W_O = torch.nn.Parameter(torch.zeros(8, 8, 64))
            self.blocks = torch.nn.ModuleList([block])

    model = FakeTLGQA()
    masks = create_param_masks(model, "l0h2")
    assert masks["blocks.0.attn.W_Q"].sum().item() == 64 * 8
    assert masks["blocks.0.attn.W_O"].sum().item() == 8 * 64
    assert masks["blocks.0.attn._W_K"].sum().item() == 64 * 8
    assert masks["blocks.0.attn._W_V"].sum().item() == 64 * 8
