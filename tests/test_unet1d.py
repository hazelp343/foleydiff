from __future__ import annotations

import torch

from foleydiff.config import UNetConfig
from foleydiff.models.unet1d import UNet1D


def _unet():
    return UNet1D(
        UNetConfig(
            in_channels=4,
            base_channels=16,
            channel_multipliers=(1, 2),
            attention_resolutions=(2,),
            context_dim=8,
            num_heads=4,
        )
    )


def test_unet_output_matches_input_shape():
    unet = _unet()
    x = torch.randn(2, 4, 16)
    t = torch.randint(0, 1000, (2,))
    context = torch.randn(2, 5, 8)
    out = unet(x, t, context)
    assert out.shape == x.shape


def test_unet_handles_scalar_timestep():
    unet = _unet()
    x = torch.randn(1, 4, 16)
    out = unet(x, torch.tensor(7), torch.randn(1, 3, 8))
    assert out.shape == x.shape


def test_unet_accepts_odd_length():
    # The up path realigns with interpolation, so non-power-of-two lengths work.
    unet = _unet()
    x = torch.randn(2, 4, 13)
    out = unet(x, torch.randint(0, 1000, (2,)), torch.randn(2, 4, 8))
    assert out.shape == x.shape


def test_unet_runs_without_context():
    unet = _unet()
    x = torch.randn(2, 4, 16)
    out = unet(x, torch.randint(0, 1000, (2,)), None)
    assert out.shape == x.shape
