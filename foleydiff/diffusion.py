"""Gaussian diffusion: the forward (noising) and loss machinery."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .config import DiffusionConfig
from .schedules import make_beta_schedule


def extract(values: Tensor, t: Tensor, broadcast_shape: torch.Size) -> Tensor:
    """Gather per-sample scalars at timesteps ``t`` and broadcast them."""
    batch = t.shape[0]
    out = values.to(t.device).gather(0, t)
    return out.reshape(batch, *([1] * (len(broadcast_shape) - 1)))


class GaussianDiffusion(nn.Module):
    """Forward process for DDPM-style diffusion (epsilon parametrisation)."""

    betas: Tensor
    alphas_cumprod: Tensor
    alphas_cumprod_prev: Tensor
    sqrt_alphas_cumprod: Tensor
    sqrt_one_minus_alphas_cumprod: Tensor
    posterior_variance: Tensor

    def __init__(self, config: Optional[DiffusionConfig] = None) -> None:
        super().__init__()
        self.config = config or DiffusionConfig()
        betas = make_beta_schedule(
            self.config.beta_schedule,
            self.config.num_train_timesteps,
            self.config.beta_start,
            self.config.beta_end,
        )
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)

        self.register_buffer("betas", betas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("alphas_cumprod_prev", alphas_cumprod_prev)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer(
            "sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod)
        )
        posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        self.register_buffer("posterior_variance", posterior_variance)

    @property
    def num_timesteps(self) -> int:
        return self.config.num_train_timesteps

    def q_sample(
        self, x_start: Tensor, t: Tensor, noise: Optional[Tensor] = None
    ) -> Tensor:
        """Sample ``x_t ~ q(x_t | x_0)`` for each timestep in ``t``."""
        if noise is None:
            noise = torch.randn_like(x_start)
        sqrt_acp = extract(self.sqrt_alphas_cumprod, t, x_start.shape)
        sqrt_om = extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape)
        return sqrt_acp * x_start + sqrt_om * noise

    def predict_start_from_noise(self, x_t: Tensor, t: Tensor, noise: Tensor) -> Tensor:
        sqrt_acp = extract(self.sqrt_alphas_cumprod, t, x_t.shape)
        sqrt_om = extract(self.sqrt_one_minus_alphas_cumprod, t, x_t.shape)
        return (x_t - sqrt_om * noise) / sqrt_acp

    def to_x0_eps(
        self, model_output: Tensor, x_t: Tensor, t: Tensor
    ) -> Tuple[Tensor, Tensor]:
        """Convert a raw model prediction into ``(x0, epsilon)``."""
        eps = model_output
        x0 = self.predict_start_from_noise(x_t, t, eps)
        return x0, eps

    def loss(
        self,
        model: nn.Module,
        x_start: Tensor,
        t: Tensor,
        *,
        context: Optional[Tensor] = None,
        noise: Optional[Tensor] = None,
    ) -> Tensor:
        """Mean-squared denoising loss for a batch of clean samples."""
        if noise is None:
            noise = torch.randn_like(x_start)
        x_t = self.q_sample(x_start, t, noise)
        prediction = model(x_t, t, context=context)
        return F.mse_loss(prediction, noise)
