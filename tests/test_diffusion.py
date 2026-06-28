from __future__ import annotations

import pytest
import torch

from foleydiff.config import DiffusionConfig
from foleydiff.diffusion import GaussianDiffusion, extract


def _batch(diffusion):
    x0 = torch.randn(2, 4, 8)
    noise = torch.randn_like(x0)
    t = torch.randint(0, diffusion.num_timesteps, (2,))
    return x0, noise, t


def test_extract_broadcasts_rank():
    values = torch.arange(10.0)
    t = torch.tensor([3, 7])
    out = extract(values, t, torch.Size([2, 5, 6]))
    assert out.shape == (2, 1, 1)
    assert torch.allclose(out.flatten(), torch.tensor([3.0, 7.0]))


def test_q_sample_preserves_shape():
    diffusion = GaussianDiffusion(DiffusionConfig(num_train_timesteps=50))
    x0, noise, t = _batch(diffusion)
    x_t = diffusion.q_sample(x0, t, noise)
    assert x_t.shape == x0.shape


def test_predict_start_from_noise_inverts_q_sample():
    diffusion = GaussianDiffusion(DiffusionConfig(num_train_timesteps=50))
    x0, noise, t = _batch(diffusion)
    x_t = diffusion.q_sample(x0, t, noise)
    recovered = diffusion.predict_start_from_noise(x_t, t, noise)
    assert torch.allclose(recovered, x0, atol=1e-4)


def test_velocity_parametrisation_roundtrips():
    diffusion = GaussianDiffusion(DiffusionConfig(num_train_timesteps=50))
    x0, noise, t = _batch(diffusion)
    x_t = diffusion.q_sample(x0, t, noise)
    v = diffusion.get_velocity(x0, noise, t)
    recovered = diffusion.predict_start_from_v(x_t, t, v)
    assert torch.allclose(recovered, x0, atol=1e-4)


@pytest.mark.parametrize("prediction_type", ["epsilon", "v_prediction", "sample"])
def test_to_x0_eps_is_self_consistent(prediction_type):
    diffusion = GaussianDiffusion(
        DiffusionConfig(num_train_timesteps=50, prediction_type=prediction_type)
    )
    x0, noise, t = _batch(diffusion)
    x_t = diffusion.q_sample(x0, t, noise)
    target = diffusion.target_for(x0, noise, t)
    pred_x0, pred_eps = diffusion.to_x0_eps(target, x_t, t)
    assert torch.allclose(pred_x0, x0, atol=1e-3)
    assert torch.allclose(pred_eps, noise, atol=1e-3)


def test_loss_is_scalar_and_finite():
    diffusion = GaussianDiffusion(DiffusionConfig(num_train_timesteps=50))
    x0, _, t = _batch(diffusion)

    def model(x, timesteps, context=None):
        return torch.zeros_like(x)

    loss = diffusion.loss(model, x0, t)
    assert loss.ndim == 0
    assert torch.isfinite(loss)
