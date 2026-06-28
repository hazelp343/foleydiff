from __future__ import annotations

import torch

from foleydiff.audio.io import load_wav, save_wav


def test_save_then_load_mono(tmp_path):
    path = tmp_path / "mono.wav"
    waveform = torch.sin(torch.linspace(0, 6.28, 8000))
    save_wav(path, waveform, 16000)
    loaded, sr = load_wav(path)
    assert sr == 16000
    assert loaded.shape == (1, 8000)
    assert torch.allclose(loaded[0], waveform, atol=1e-3)


def test_save_then_load_stereo(tmp_path):
    path = tmp_path / "stereo.wav"
    waveform = torch.randn(2, 4000) * 0.5
    save_wav(path, waveform, 22050)
    loaded, sr = load_wav(path)
    assert sr == 22050
    assert loaded.shape == (2, 4000)


def test_values_are_clipped(tmp_path):
    path = tmp_path / "loud.wav"
    save_wav(path, torch.full((100,), 5.0), 16000)
    loaded, _ = load_wav(path)
    assert loaded.max() <= 1.0
