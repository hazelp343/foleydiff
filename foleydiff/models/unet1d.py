"""A conditional 1-D U-Net denoiser.

The network operates on latent sequences of shape ``(batch, channels, time)``
produced by :class:`~foleydiff.models.autoencoder.AudioAutoencoder`. It is
conditioned on a diffusion timestep and, optionally, a text ``context`` that is
injected through cross-attention. The up path realigns feature lengths with
interpolation, so the model accepts latents of any temporal length rather than
only powers of two.
"""

from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..config import UNetConfig
from .blocks import (
    CrossAttention1d,
    Downsample1d,
    ResidualBlock1d,
    SelfAttention1d,
    SinusoidalPosEmb,
    Upsample1d,
    normalization,
)


def _align(x: Tensor, length: int) -> Tensor:
    """Resize ``x`` along the time axis to ``length`` if needed."""
    if x.shape[-1] == length:
        return x
    return F.interpolate(x, size=length, mode="nearest")


class _AttentionPair(nn.Module):
    """Self-attention followed by (optional) cross-attention."""

    def __init__(self, channels: int, context_dim: int, num_heads: int) -> None:
        super().__init__()
        self.self_attn = SelfAttention1d(channels, num_heads)
        self.cross_attn = CrossAttention1d(channels, context_dim, num_heads)

    def forward(self, x: Tensor, context: Optional[Tensor]) -> Tensor:
        x = self.self_attn(x)
        x = self.cross_attn(x, context)
        return x


class UNet1D(nn.Module):
    """Timestep- and text-conditioned 1-D U-Net."""

    def __init__(self, config: Optional[UNetConfig] = None) -> None:
        super().__init__()
        self.config = config or UNetConfig()
        cfg = self.config
        time_dim = cfg.base_channels * 4
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(cfg.base_channels),
            nn.Linear(cfg.base_channels, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )

        chs = [cfg.base_channels * m for m in cfg.channel_multipliers]
        levels = len(chs)
        self.conv_in = nn.Conv1d(cfg.in_channels, cfg.base_channels, 3, padding=1)

        def use_attn(level: int) -> bool:
            return (2**level) in cfg.attention_resolutions

        # -- down path --
        self.down_blocks = nn.ModuleList()
        self.down_attn = nn.ModuleList()
        self.downsamplers = nn.ModuleList()
        block_in = cfg.base_channels
        for i in range(levels):
            out = chs[i]
            stage = nn.ModuleList([ResidualBlock1d(block_in, out, time_dim, cfg.dropout)])
            for _ in range(cfg.num_res_blocks - 1):
                stage.append(ResidualBlock1d(out, out, time_dim, cfg.dropout))
            self.down_blocks.append(stage)
            self.down_attn.append(
                _AttentionPair(out, cfg.context_dim, cfg.num_heads) if use_attn(i) else None
            )
            self.downsamplers.append(Downsample1d(out) if i < levels - 1 else nn.Identity())
            block_in = out

        # -- middle --
        self.mid_block1 = ResidualBlock1d(block_in, block_in, time_dim, cfg.dropout)
        self.mid_attn = _AttentionPair(block_in, cfg.context_dim, cfg.num_heads)
        self.mid_block2 = ResidualBlock1d(block_in, block_in, time_dim, cfg.dropout)

        # -- up path --
        self.up_blocks = nn.ModuleList()
        self.up_attn = nn.ModuleList()
        self.upsamplers = nn.ModuleList()
        h_ch = block_in
        for i in reversed(range(levels)):
            out = chs[i - 1] if i > 0 else cfg.base_channels
            stage = nn.ModuleList(
                [ResidualBlock1d(h_ch + chs[i], out, time_dim, cfg.dropout)]
            )
            for _ in range(cfg.num_res_blocks - 1):
                stage.append(ResidualBlock1d(out, out, time_dim, cfg.dropout))
            self.up_blocks.append(stage)
            self.up_attn.append(
                _AttentionPair(out, cfg.context_dim, cfg.num_heads) if use_attn(i) else None
            )
            self.upsamplers.append(Upsample1d(out) if i > 0 else nn.Identity())
            h_ch = out

        self.norm_out = normalization(cfg.base_channels)
        self.conv_out = nn.Conv1d(cfg.base_channels, cfg.in_channels, 3, padding=1)

    def forward(
        self, x: Tensor, timesteps: Tensor, context: Optional[Tensor] = None
    ) -> Tensor:
        """Predict the diffusion target for noisy latents ``x`` at ``timesteps``."""
        if timesteps.ndim == 0:
            timesteps = timesteps.expand(x.shape[0])
        t_emb = self.time_mlp(timesteps)

        h = self.conv_in(x)
        skips: List[Tensor] = []
        for stage, attn, down in zip(self.down_blocks, self.down_attn, self.downsamplers):
            for block in stage:
                h = block(h, t_emb)
            if attn is not None:
                h = attn(h, context)
            skips.append(h)
            h = down(h)

        h = self.mid_block1(h, t_emb)
        h = self.mid_attn(h, context)
        h = self.mid_block2(h, t_emb)

        for stage, attn, up in zip(self.up_blocks, self.up_attn, self.upsamplers):
            skip = skips.pop()
            h = _align(h, skip.shape[-1])
            h = torch.cat([h, skip], dim=1)
            for block in stage:
                h = block(h, t_emb)
            if attn is not None:
                h = attn(h, context)
            h = up(h)

        h = self.conv_out(F.silu(self.norm_out(h)))
        return h
