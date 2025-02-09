"""Reusable 1-D building blocks for the denoiser and autoencoder.

Everything here operates on ``(batch, channels, time)`` tensors. Attention
blocks additionally accept a ``context`` of shape ``(batch, length, dim)`` for
text conditioning.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def _num_groups(channels: int, maximum: int = 8) -> int:
    """Pick a GroupNorm group count that divides ``channels``."""
    for groups in range(min(maximum, channels), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


def normalization(channels: int) -> nn.GroupNorm:
    """GroupNorm with an automatically chosen, valid group count."""
    return nn.GroupNorm(_num_groups(channels), channels, eps=1e-6)


class SinusoidalPosEmb(nn.Module):
    """Classic transformer sinusoidal embedding of a scalar timestep."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        if dim % 2 != 0:
            raise ValueError("SinusoidalPosEmb dim must be even")
        self.dim = dim

    def forward(self, t: Tensor) -> Tensor:
        device = t.device
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=device) / (half - 1)
        )
        args = t.float()[:, None] * freqs[None, :]
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class Downsample1d(nn.Module):
    """Halve the time axis with a strided convolution."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv1d(channels, channels, 3, stride=2, padding=1)

    def forward(self, x: Tensor) -> Tensor:
        return self.conv(x)


class Upsample1d(nn.Module):
    """Double the time axis with nearest-neighbour upsampling + conv."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv1d(channels, channels, 3, padding=1)

    def forward(self, x: Tensor) -> Tensor:
        x = F.interpolate(x, scale_factor=2.0, mode="nearest")
        return self.conv(x)


class ResidualBlock1d(nn.Module):
    """Two convs with a FiLM-style timestep injection and a residual skip."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        time_dim: Optional[int] = None,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm1 = normalization(in_channels)
        self.conv1 = nn.Conv1d(in_channels, out_channels, 3, padding=1)
        self.time_proj = nn.Linear(time_dim, out_channels) if time_dim is not None else None
        self.norm2 = normalization(out_channels)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(out_channels, out_channels, 3, padding=1)
        self.skip = (
            nn.Conv1d(in_channels, out_channels, 1)
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x: Tensor, time_emb: Optional[Tensor] = None) -> Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        if self.time_proj is not None and time_emb is not None:
            h = h + self.time_proj(F.silu(time_emb))[:, :, None]
        h = self.conv2(self.dropout(F.silu(self.norm2(h))))
        return h + self.skip(x)


class SelfAttention1d(nn.Module):
    """Multi-head self-attention over the time axis."""

    def __init__(self, channels: int, num_heads: int = 4) -> None:
        super().__init__()
        if channels % num_heads != 0:
            raise ValueError("channels must be divisible by num_heads")
        self.num_heads = num_heads
        self.norm = normalization(channels)
        self.qkv = nn.Conv1d(channels, channels * 3, 1)
        self.proj = nn.Conv1d(channels, channels, 1)

    def forward(self, x: Tensor) -> Tensor:
        b, c, t = x.shape
        h = self.norm(x)
        q, k, v = self.qkv(h).chunk(3, dim=1)
        q, k, v = (
            tensor.reshape(b, self.num_heads, c // self.num_heads, t).transpose(-1, -2)
            for tensor in (q, k, v)
        )
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(-1, -2).reshape(b, c, t)
        return x + self.proj(out)


class CrossAttention1d(nn.Module):
    """Attend the time axis to an external context (e.g. a text embedding)."""

    def __init__(self, query_dim: int, context_dim: int, num_heads: int = 4) -> None:
        super().__init__()
        if query_dim % num_heads != 0:
            raise ValueError("query_dim must be divisible by num_heads")
        self.num_heads = num_heads
        self.norm = normalization(query_dim)
        self.to_q = nn.Linear(query_dim, query_dim, bias=False)
        self.to_k = nn.Linear(context_dim, query_dim, bias=False)
        self.to_v = nn.Linear(context_dim, query_dim, bias=False)
        self.to_out = nn.Linear(query_dim, query_dim)

    def _split(self, tensor: Tensor) -> Tensor:
        b, n, c = tensor.shape
        return tensor.reshape(b, n, self.num_heads, c // self.num_heads).transpose(1, 2)

    def forward(self, x: Tensor, context: Optional[Tensor] = None) -> Tensor:
        if context is None:
            return x
        b, c, t = x.shape
        h = self.norm(x).transpose(1, 2)  # (B, T, C)
        q = self._split(self.to_q(h))
        k = self._split(self.to_k(context))
        v = self._split(self.to_v(context))
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).reshape(b, t, c)
        out = self.to_out(out).transpose(1, 2)
        return x + out
