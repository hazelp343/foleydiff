"""A small mel-spectrogram variational autoencoder.

Mel frames enter as ``(batch, n_mels, time)`` -- the mel bands are treated as
convolution channels and only the *time* axis is down/up-sampled. The encoder
produces a diagonal-Gaussian posterior over a compact latent sequence that the
diffusion model then learns to generate.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..config import AutoencoderConfig
from .blocks import Downsample1d, ResidualBlock1d, Upsample1d, normalization


class DiagonalGaussian:
    """A diagonal Gaussian parametrised by stacked ``[mean, logvar]`` channels."""

    def __init__(self, parameters: Tensor) -> None:
        self.mean, self.logvar = parameters.chunk(2, dim=1)
        self.logvar = torch.clamp(self.logvar, -30.0, 20.0)
        self.std = torch.exp(0.5 * self.logvar)

    def sample(self, generator: Optional[torch.Generator] = None) -> Tensor:
        noise = torch.randn(
            self.mean.shape,
            generator=generator,
            device=self.mean.device,
            dtype=self.mean.dtype,
        )
        return self.mean + self.std * noise

    def mode(self) -> Tensor:
        """The most likely latent (the mean)."""
        return self.mean

    def kl(self) -> Tensor:
        """KL divergence to a standard normal, averaged over the batch."""
        per_sample = 0.5 * torch.sum(
            self.mean**2 + self.std**2 - 1.0 - self.logvar,
            dim=[1, 2],
        )
        return per_sample.mean()


class AudioAutoencoder(nn.Module):
    """Time-axis convolutional VAE over mel-spectrograms."""

    def __init__(self, config: Optional[AutoencoderConfig] = None) -> None:
        super().__init__()
        self.config = config or AutoencoderConfig()
        cfg = self.config
        chs = [cfg.hidden_channels * m for m in cfg.channel_multipliers]
        levels = len(chs)
        self.downscale = cfg.downscale_factor

        # -- encoder --
        self.enc_in = nn.Conv1d(cfg.n_mels, chs[0], 3, padding=1)
        self.enc_blocks = nn.ModuleList()
        self.enc_down = nn.ModuleList()
        block_in = chs[0]
        for i in range(levels):
            stage = nn.ModuleList([ResidualBlock1d(block_in, chs[i])])
            for _ in range(cfg.num_res_blocks - 1):
                stage.append(ResidualBlock1d(chs[i], chs[i]))
            self.enc_blocks.append(stage)
            self.enc_down.append(Downsample1d(chs[i]) if i < levels - 1 else nn.Identity())
            block_in = chs[i]
        self.enc_norm = normalization(chs[-1])
        self.enc_out = nn.Conv1d(chs[-1], cfg.latent_channels * 2, 3, padding=1)

        # -- decoder --
        self.dec_in = nn.Conv1d(cfg.latent_channels, chs[-1], 3, padding=1)
        self.dec_blocks = nn.ModuleList()
        self.dec_up = nn.ModuleList()
        block_in = chs[-1]
        for i in reversed(range(levels)):
            stage = nn.ModuleList([ResidualBlock1d(block_in, chs[i])])
            for _ in range(cfg.num_res_blocks - 1):
                stage.append(ResidualBlock1d(chs[i], chs[i]))
            self.dec_blocks.append(stage)
            self.dec_up.append(Upsample1d(chs[i]) if i > 0 else nn.Identity())
            block_in = chs[i]
        self.dec_norm = normalization(chs[0])
        self.dec_out = nn.Conv1d(chs[0], cfg.n_mels, 3, padding=1)

    # -- shape helpers ----------------------------------------------------
    def latent_length(self, n_frames: int) -> int:
        """Latent time length for ``n_frames`` mel frames."""
        return -(-n_frames // self.downscale)  # ceil division

    def _pad_time(self, x: Tensor) -> Tensor:
        remainder = x.shape[-1] % self.downscale
        if remainder:
            x = F.pad(x, (0, self.downscale - remainder), mode="replicate")
        return x

    # -- forward ----------------------------------------------------------
    def encode(self, mel: Tensor) -> DiagonalGaussian:
        """Encode mel frames into a diagonal-Gaussian latent posterior."""
        h = self.enc_in(self._pad_time(mel))
        for stage, down in zip(self.enc_blocks, self.enc_down):
            for block in stage:
                h = block(h)
            h = down(h)
        moments = self.enc_out(F.silu(self.enc_norm(h)))
        moments = moments * self.config.scale_factor
        return DiagonalGaussian(moments)

    def decode(self, z: Tensor, length: Optional[int] = None) -> Tensor:
        """Decode a latent back to mel frames, optionally cropped to ``length``."""
        z = z / self.config.scale_factor
        h = self.dec_in(z)
        for stage, up in zip(self.dec_blocks, self.dec_up):
            for block in stage:
                h = block(h)
            h = up(h)
        mel = self.dec_out(F.silu(self.dec_norm(h)))
        if length is not None and mel.shape[-1] != length:
            mel = (
                mel[..., :length]
                if mel.shape[-1] > length
                else F.pad(mel, (0, length - mel.shape[-1]))
            )
        return mel

    def forward(self, mel: Tensor) -> tuple[Tensor, DiagonalGaussian]:
        """Reconstruct ``mel`` and return ``(reconstruction, posterior)``."""
        posterior = self.encode(mel)
        recon = self.decode(posterior.sample(), length=mel.shape[-1])
        return recon, posterior
