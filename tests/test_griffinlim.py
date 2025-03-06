from __future__ import annotations

import math

import torch

from foleydiff.audio.griffinlim import GriffinLimVocoder, griffin_lim, mel_to_linear
from foleydiff.audio.mel import MelSpectrogram, mel_filterbank
from foleydiff.config import MelConfig


def test_mel_to_linear_is_non_negative():
    cfg = MelConfig(n_fft=256, n_mels=16)
    fb = mel_filterbank(cfg)
    mel = torch.rand(1, 16, 8)
    linear = mel_to_linear(mel, fb)
    assert linear.shape == (1, cfg.n_freqs, 8)
    assert torch.all(linear >= 0)


def test_griffin_lim_reconstructs_a_tone():
    n_fft, hop, n = 256, 64, 4096
    t = torch.arange(n) / 8000.0
    tone = torch.sin(2 * math.pi * 440.0 * t)
    window = torch.hann_window(n_fft)
    spec = torch.stft(
        tone,
        n_fft=n_fft,
        hop_length=hop,
        win_length=n_fft,
        window=window,
        return_complex=True,
    )
    magnitude = spec.abs().unsqueeze(0)
    recon = griffin_lim(magnitude, n_fft, hop, n_fft, window, n_iter=60, length=n)[0]
    # Griffin-Lim preserves magnitude but not absolute phase, so compare in the
    # spectral domain: the dominant frequency bin must survive reconstruction.
    recon_mag = torch.stft(
        recon,
        n_fft=n_fft,
        hop_length=hop,
        win_length=n_fft,
        window=window,
        return_complex=True,
    ).abs()
    assert recon_mag.mean(dim=-1).argmax() == magnitude[0].mean(dim=-1).argmax()
    assert torch.isfinite(recon).all()


def test_vocoder_output_length():
    cfg = MelConfig(n_fft=256, hop_length=64, win_length=256, n_mels=16)
    mel_fn = MelSpectrogram(cfg)
    vocoder = GriffinLimVocoder(cfg, n_iter=8)
    waveform = torch.randn(1, 4096)
    mel = mel_fn(waveform)
    out = vocoder(mel, length=4096)
    assert out.shape == (1, 4096)
    assert torch.isfinite(out).all()
