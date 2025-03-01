"""Griffin-Lim vocoding: turn a (power) mel-spectrogram back into audio."""

from __future__ import annotations

import math
from typing import Optional

import torch
from torch import Tensor, nn

from ..config import MelConfig
from .mel import mel_filterbank


def mel_to_linear(mel: Tensor, filterbank: Tensor) -> Tensor:
    """Approximate a linear magnitude spectrogram from a mel one."""
    inverse = torch.linalg.pinv(filterbank)
    linear = torch.matmul(inverse, mel)
    return torch.clamp(linear, min=0.0)


def griffin_lim(
    magnitude: Tensor,
    n_fft: int,
    hop_length: int,
    win_length: int,
    window: Tensor,
    n_iter: int = 32,
    momentum: float = 0.99,
    length: Optional[int] = None,
    generator: Optional[torch.Generator] = None,
) -> Tensor:
    """Estimate a waveform from a linear magnitude spectrogram."""
    if not 0.0 <= momentum < 1.0:
        raise ValueError("momentum must be in [0, 1)")
    rand = torch.rand(magnitude.shape, generator=generator, device=magnitude.device)
    angles = torch.exp(2j * math.pi * rand)
    rebuilt = torch.zeros(magnitude.shape, dtype=torch.complex64, device=magnitude.device)

    for _ in range(n_iter):
        previous = rebuilt
        inverse = torch.istft(
            magnitude * angles,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length,
            window=window,
        )
        rebuilt = torch.stft(
            inverse,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length,
            window=window,
            center=True,
            return_complex=True,
        )
        angles = rebuilt - (momentum / (1 + momentum)) * previous
        angles = angles / (angles.abs() + 1e-16)

    return torch.istft(
        magnitude * angles,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        length=length,
    )


class GriffinLimVocoder(nn.Module):
    """Mel-spectrogram -> waveform via mel inversion + Griffin-Lim."""

    window: Tensor
    filterbank: Tensor

    def __init__(
        self, config: Optional[MelConfig] = None, n_iter: int = 32, momentum: float = 0.99
    ) -> None:
        super().__init__()
        self.config = config or MelConfig()
        self.n_iter = n_iter
        self.momentum = momentum
        self.register_buffer("window", torch.hann_window(self.config.win_length))
        self.register_buffer("filterbank", mel_filterbank(self.config))

    def forward(
        self,
        mel: Tensor,
        length: Optional[int] = None,
        generator: Optional[torch.Generator] = None,
    ) -> Tensor:
        """Convert a power mel-spectrogram ``(batch, n_mels, frames)`` to audio."""
        if mel.ndim != 3:
            raise ValueError("expected mel of shape (batch, n_mels, frames)")
        linear = mel_to_linear(mel, self.filterbank)
        return griffin_lim(
            linear,
            n_fft=self.config.n_fft,
            hop_length=self.config.hop_length,
            win_length=self.config.win_length,
            window=self.window,
            n_iter=self.n_iter,
            momentum=self.momentum,
            length=length,
            generator=generator,
        )
