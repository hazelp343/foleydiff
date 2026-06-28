from __future__ import annotations

import torch

from foleydiff.models.blocks import (
    CrossAttention1d,
    Downsample1d,
    ResidualBlock1d,
    SelfAttention1d,
    SinusoidalPosEmb,
    Upsample1d,
    normalization,
)


def test_normalization_picks_valid_groups():
    # 12 channels is not divisible by 8, so a smaller valid group count is used.
    norm = normalization(12)
    assert 12 % norm.num_groups == 0


def test_sinusoidal_pos_emb_shape():
    emb = SinusoidalPosEmb(16)
    out = emb(torch.arange(5))
    assert out.shape == (5, 16)


def test_residual_block_changes_channels():
    block = ResidualBlock1d(8, 16, time_dim=32)
    x = torch.randn(2, 8, 20)
    t = torch.randn(2, 32)
    out = block(x, t)
    assert out.shape == (2, 16, 20)


def test_residual_block_without_time():
    block = ResidualBlock1d(4, 4)
    x = torch.randn(1, 4, 10)
    assert block(x).shape == x.shape


def test_downsample_and_upsample_invert_length():
    x = torch.randn(2, 6, 16)
    down = Downsample1d(6)(x)
    assert down.shape[-1] == 8
    up = Upsample1d(6)(down)
    assert up.shape[-1] == 16


def test_self_attention_shape_preserved():
    attn = SelfAttention1d(16, num_heads=4)
    x = torch.randn(2, 16, 12)
    assert attn(x).shape == x.shape


def test_cross_attention_uses_context():
    attn = CrossAttention1d(query_dim=16, context_dim=8, num_heads=4)
    x = torch.randn(2, 16, 12)
    context = torch.randn(2, 5, 8)
    out = attn(x, context)
    assert out.shape == x.shape
    # Without a context, cross-attention is an identity.
    assert torch.equal(attn(x, None), x)
