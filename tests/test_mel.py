from __future__ import annotations

import torch

from foleydiff.audio.mel import MelSpectrogram, hz_to_mel, mel_filterbank, mel_to_hz
from foleydiff.config import MelConfig


def test_filterbank_shape():
    cfg = MelConfig(n_fft=256, n_mels=32)
    fb = mel_filterbank(cfg)
    assert fb.shape == (32, cfg.n_freqs)
    assert torch.all(fb >= 0)


def test_mel_spectrogram_frame_count():
    cfg = MelConfig(n_fft=256, hop_length=64, win_length=256, n_mels=32)
    mel = MelSpectrogram(cfg)
    waveform = torch.randn(2, 4096)
    spec = mel(waveform)
    assert spec.shape[:2] == (2, 32)
    assert spec.shape[-1] == 1 + 4096 // 64


def test_mel_handles_unbatched_audio():
    mel = MelSpectrogram(MelConfig(n_fft=256, hop_length=64, win_length=256, n_mels=16))
    spec = mel(torch.randn(2048))
    assert spec.shape[0] == 16


def test_compress_decompress_roundtrip():
    mel = torch.rand(2, 16, 10) + 0.1
    restored = MelSpectrogram.decompress(MelSpectrogram.compress(mel))
    assert torch.allclose(restored, mel, atol=1e-4)


def test_hz_mel_inverse():
    freq = 4000.0
    back = mel_to_hz(torch.tensor([hz_to_mel(freq)]))
    assert torch.allclose(back, torch.tensor([freq]), atol=1.0)
