"""Mel-spectrogram analysis: STFT + a triangular mel filterbank.

The defaults (16 kHz, ``n_fft=1024``, ``hop=256``, 64 mels) follow the AudioLDM
family so the front end is familiar to anyone coming from that ecosystem. The
filterbank is exposed as a buffer so the Griffin-Lim vocoder can build its
pseudo-inverse without recomputing anything.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
from torch import Tensor, nn

from ..config import MelConfig

_LOG_FLOOR = 1e-5


def hz_to_mel(freq: float, mel_scale: str = "htk") -> float:
    """Convert a frequency in Hz to the mel scale."""
    if mel_scale == "htk":
        return 2595.0 * math.log10(1.0 + freq / 700.0)
    # Slaney scale: linear below 1 kHz, log above.
    f_min, f_sp = 0.0, 200.0 / 3
    mel = (freq - f_min) / f_sp
    min_log_hz, min_log_mel = 1000.0, (1000.0 - f_min) / f_sp
    logstep = math.log(6.4) / 27.0
    if freq >= min_log_hz:
        mel = min_log_mel + math.log(freq / min_log_hz) / logstep
    return mel


def mel_to_hz(mels: Tensor, mel_scale: str = "htk") -> Tensor:
    """Convert mel-scale values back to Hz (vectorised)."""
    if mel_scale == "htk":
        return 700.0 * (10.0 ** (mels / 2595.0) - 1.0)
    f_min, f_sp = 0.0, 200.0 / 3
    freqs = f_min + f_sp * mels
    min_log_hz, min_log_mel = 1000.0, (1000.0 - f_min) / f_sp
    logstep = math.log(6.4) / 27.0
    log_region = mels >= min_log_mel
    freqs[log_region] = min_log_hz * torch.exp(logstep * (mels[log_region] - min_log_mel))
    return freqs


def mel_filterbank(config: MelConfig) -> Tensor:
    """Build a ``(n_mels, n_freqs)`` triangular mel filterbank."""
    n_freqs = config.n_freqs
    all_freqs = torch.linspace(0, config.sample_rate / 2, n_freqs)
    m_min = hz_to_mel(config.f_min, config.mel_scale)
    m_max = hz_to_mel(config.f_max, config.mel_scale)
    m_pts = torch.linspace(m_min, m_max, config.n_mels + 2)
    f_pts = mel_to_hz(m_pts, config.mel_scale)

    f_diff = f_pts[1:] - f_pts[:-1]
    slopes = f_pts.unsqueeze(0) - all_freqs.unsqueeze(1)  # (n_freqs, n_mels + 2)
    down = -slopes[:, :-2] / f_diff[:-1]
    up = slopes[:, 2:] / f_diff[1:]
    fb = torch.clamp(torch.minimum(down, up), min=0.0)  # (n_freqs, n_mels)

    if config.norm == "slaney":
        enorm = 2.0 / (f_pts[2 : config.n_mels + 2] - f_pts[: config.n_mels])
        fb = fb * enorm.unsqueeze(0)
    return fb.transpose(0, 1).contiguous()  # (n_mels, n_freqs)


class MelSpectrogram(nn.Module):
    """Turn a waveform into a (power) mel-spectrogram."""

    window: Tensor
    filterbank: Tensor

    def __init__(self, config: Optional[MelConfig] = None) -> None:
        super().__init__()
        self.config = config or MelConfig()
        self.register_buffer("window", torch.hann_window(self.config.win_length))
        self.register_buffer("filterbank", mel_filterbank(self.config))

    def forward(self, waveform: Tensor) -> Tensor:
        """Map ``(..., samples)`` audio to ``(..., n_mels, frames)``."""
        cfg = self.config
        leading = waveform.shape[:-1]
        flat = waveform.reshape(-1, waveform.shape[-1])
        spec = torch.stft(
            flat,
            n_fft=cfg.n_fft,
            hop_length=cfg.hop_length,
            win_length=cfg.win_length,
            window=self.window,
            center=True,
            pad_mode="reflect",
            return_complex=True,
        )
        magnitude = spec.abs()
        if cfg.power != 1.0:
            magnitude = magnitude.pow(cfg.power)
        mel = torch.matmul(self.filterbank, magnitude)  # (B, n_mels, frames)
        return mel.reshape(*leading, cfg.n_mels, mel.shape[-1])

    @staticmethod
    def compress(mel: Tensor) -> Tensor:
        """Log-compress a power mel-spectrogram for the autoencoder."""
        return torch.log(torch.clamp(mel, min=_LOG_FLOOR))

    @staticmethod
    def decompress(log_mel: Tensor) -> Tensor:
        """Invert :meth:`compress`."""
        return torch.exp(log_mel)
