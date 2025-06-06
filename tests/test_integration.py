"""End-to-end smoke tests: a training step and full generation."""

from __future__ import annotations

import torch

from foleydiff import TextToAudioPipeline


def test_single_training_step_produces_gradients(pipeline: TextToAudioPipeline):
    diffusion = pipeline.diffusion
    unet = pipeline.unet
    unet.train()

    latent = pipeline.encode_audio(torch.randn(2, 8000))
    context = pipeline.text_encoder.encode(["rain", "wind"])
    t = torch.randint(0, diffusion.num_timesteps, (latent.shape[0],))

    loss = diffusion.loss(unet, latent, t, context=context)
    loss.backward()

    grads = [p.grad for p in unet.parameters() if p.grad is not None]
    assert grads, "expected at least one gradient"
    assert torch.isfinite(loss)


def test_generate_then_roundtrips_through_encode(pipeline: TextToAudioPipeline):
    audio = pipeline.generate("a soft chime", seconds=0.5, steps=4, seed=0)
    latent = pipeline.encode_audio(audio)
    assert latent.shape[1] == pipeline.config.autoencoder.latent_channels
    assert torch.isfinite(latent).all()
