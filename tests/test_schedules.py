from __future__ import annotations

import pytest
import torch

from foleydiff.schedules import available_schedules, make_beta_schedule


@pytest.mark.parametrize("name", available_schedules())
def test_schedule_shape_and_range(name):
    betas = make_beta_schedule(name, 100)
    assert betas.shape == (100,)
    assert torch.all(betas > 0)
    assert torch.all(betas < 1)


@pytest.mark.parametrize("name", available_schedules())
def test_alphas_cumprod_is_monotonic(name):
    betas = make_beta_schedule(name, 200)
    alphas_cumprod = torch.cumprod(1.0 - betas, dim=0)
    # alpha-bar must be non-increasing: signal decays as noise accumulates.
    assert torch.all(alphas_cumprod[1:] <= alphas_cumprod[:-1] + 1e-6)


def test_scaled_linear_matches_reference():
    betas = make_beta_schedule("scaled_linear", 4, 0.0001, 0.02)
    expected = torch.linspace(0.0001**0.5, 0.02**0.5, 4) ** 2
    assert torch.allclose(betas, expected, atol=1e-6)


def test_unknown_schedule_raises():
    with pytest.raises(ValueError):
        make_beta_schedule("nope", 10)
