"""A conditional 1-D U-Net denoiser (timestep conditioning only, for now)."""

from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..config import UNetConfig
from .blocks import (
    Downsample1d,
    ResidualBlock1d,
    SinusoidalPosEmb,
    Upsample1d,
    normalization,
)


def _align(x: Tensor, length: int) -> Tensor:
    """Resize ``x`` along the time axis to ``length`` if needed."""
    if x.shape[-1] == length:
        return x
    return F.interpolate(x, size=length, mode="nearest")


class UNet1D(nn.Module):
    """Timestep-conditioned 1-D U-Net. Text conditioning lands later."""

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

        self.down_blocks = nn.ModuleList()
        self.downsamplers = nn.ModuleList()
        block_in = cfg.base_channels
        for i in range(levels):
            self.down_blocks.append(ResidualBlock1d(block_in, chs[i], time_dim, cfg.dropout))
            self.downsamplers.append(
                Downsample1d(chs[i]) if i < levels - 1 else nn.Identity()
            )
            block_in = chs[i]

        self.mid_block1 = ResidualBlock1d(block_in, block_in, time_dim, cfg.dropout)
        self.mid_block2 = ResidualBlock1d(block_in, block_in, time_dim, cfg.dropout)

        self.up_blocks = nn.ModuleList()
        self.upsamplers = nn.ModuleList()
        h_ch = block_in
        for i in reversed(range(levels)):
            out = chs[i - 1] if i > 0 else cfg.base_channels
            self.up_blocks.append(ResidualBlock1d(h_ch + chs[i], out, time_dim, cfg.dropout))
            self.upsamplers.append(Upsample1d(out) if i > 0 else nn.Identity())
            h_ch = out

        self.norm_out = normalization(cfg.base_channels)
        self.conv_out = nn.Conv1d(cfg.base_channels, cfg.in_channels, 3, padding=1)

    def forward(
        self, x: Tensor, timesteps: Tensor, context: Optional[Tensor] = None
    ) -> Tensor:
        if timesteps.ndim == 0:
            timesteps = timesteps.expand(x.shape[0])
        t_emb = self.time_mlp(timesteps)

        h = self.conv_in(x)
        skips: List[Tensor] = []
        for block, down in zip(self.down_blocks, self.downsamplers):
            h = block(h, t_emb)
            skips.append(h)
            h = down(h)

        h = self.mid_block1(h, t_emb)
        h = self.mid_block2(h, t_emb)

        for block, up in zip(self.up_blocks, self.upsamplers):
            skip = skips.pop()
            h = _align(h, skip.shape[-1])
            h = torch.cat([h, skip], dim=1)
            h = block(h, t_emb)
            h = up(h)

        return self.conv_out(F.silu(self.norm_out(h)))
