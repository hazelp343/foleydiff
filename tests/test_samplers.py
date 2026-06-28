from __future__ import annotations

import pytest
import torch

from foleydiff.config import DiffusionConfig, UNetConfig
from foleydiff.diffusion import GaussianDiffusion
from foleydiff.models.unet1d import UNet1D
from foleydiff.samplers import DDIMSampler, DDPMSampler, available_samplers, get_sampler
from foleydiff.samplers.ddim import _respaced_timesteps


@pytest.fixture()
def model():
    return UNet1D(
        UNetConfig(
            in_channels=4, base_channels=16, channel_multipliers=(1, 2), context_dim=8
        )
    )


@pytest.fixture()
def diffusion():
    return GaussianDiffusion(DiffusionConfig(num_train_timesteps=40))


def test_registry_lists_both_samplers():
    assert set(available_samplers()) == {"ddim", "ddpm"}


def test_get_unknown_sampler_raises():
    with pytest.raises(KeyError):
        get_sampler("euler")


def test_respaced_timesteps_are_strictly_decreasing():
    steps = _respaced_timesteps(40, 8)
    assert steps[0] == 39
    assert steps[-1] == 0
    assert all(a > b for a, b in zip(steps, steps[1:]))


def test_ddim_output_shape(model, diffusion):
    sampler = DDIMSampler(eta=0.0)
    out = sampler.sample(
        model, diffusion, (2, 4, 8), num_steps=5, device=torch.device("cpu")
    )
    assert out.shape == (2, 4, 8)


def test_ddim_eta0_is_deterministic(model, diffusion):
    sampler = DDIMSampler(eta=0.0)
    g1 = torch.Generator().manual_seed(7)
    g2 = torch.Generator().manual_seed(7)
    a = sampler.sample(model, diffusion, (1, 4, 8), num_steps=5, generator=g1)
    b = sampler.sample(model, diffusion, (1, 4, 8), num_steps=5, generator=g2)
    assert torch.allclose(a, b)


def test_ddpm_output_shape_and_finite(model, diffusion):
    sampler = DDPMSampler()
    out = sampler.sample(model, diffusion, (1, 4, 8))
    assert out.shape == (1, 4, 8)
    assert torch.isfinite(out).all()


def test_guidance_runs_with_context(model, diffusion):
    sampler = DDIMSampler()
    context = torch.randn(1, 3, 8)
    uncond = torch.randn(1, 3, 8)
    out = sampler.sample(
        model,
        diffusion,
        (1, 4, 8),
        context=context,
        uncond_context=uncond,
        guidance_scale=3.0,
        num_steps=4,
    )
    assert out.shape == (1, 4, 8)
