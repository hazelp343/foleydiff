from __future__ import annotations

import torch

from foleydiff import TextToAudioPipeline


def test_generate_single_prompt_length(pipeline):
    waveform = pipeline.generate("a dog barking", seconds=0.5, steps=4, seed=0)
    assert waveform.ndim == 1
    assert waveform.shape[-1] == int(0.5 * pipeline.config.mel.sample_rate)
    assert torch.isfinite(waveform).all()


def test_generate_batch(pipeline):
    waveform = pipeline.generate(["rain", "thunder"], seconds=0.5, steps=4, seed=1)
    assert waveform.shape[0] == 2


def test_generate_is_reproducible(pipeline):
    a = pipeline.generate("wind in trees", seconds=0.5, steps=4, seed=42)
    b = pipeline.generate("wind in trees", seconds=0.5, steps=4, seed=42)
    assert torch.allclose(a, b)


def test_generate_with_ddpm(pipeline):
    waveform = pipeline.generate("footsteps", seconds=0.3, sampler="ddpm", seed=0)
    assert waveform.shape[-1] == int(0.3 * pipeline.config.mel.sample_rate)


def test_encode_audio_shape(pipeline):
    waveform = torch.randn(8000)
    latent = pipeline.encode_audio(waveform)
    assert latent.shape[1] == pipeline.config.autoencoder.latent_channels


def test_slerp_shape_preserved():
    a = torch.randn(1, 4, 8)
    b = torch.randn(1, 4, 8)
    assert TextToAudioPipeline.slerp(a, b, 0.5).shape == a.shape


def test_num_parameters_positive(pipeline):
    assert pipeline.num_parameters() > 0
