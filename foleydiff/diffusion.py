"""Gaussian diffusion: the forward (noising) and loss machinery.

This module owns the schedule-derived constants (``alphas_cumprod`` and
friends) and the algebra that converts between the three quantities a denoiser
might predict -- the noise ``epsilon``, the clean sample ``x0`` and the
velocity ``v``. Samplers consume :meth:`GaussianDiffusion.to_x0_eps` and never
need to know which parametrisation the model was trained with.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .config import DiffusionConfig
from .schedules import make_beta_schedule


def extract(values: Tensor, t: Tensor, broadcast_shape: torch.Size) -> Tensor:
    """Gather per-sample scalars at timesteps ``t`` and broadcast them.

    ``values`` is a 1-D buffer indexed by timestep; ``t`` holds one timestep
    per batch element. The result has shape ``(B, 1, 1, ...)`` matching the rank
    of ``broadcast_shape`` so it multiplies cleanly against a batch of tensors.
    """
    batch = t.shape[0]
    out = values.to(t.device).gather(0, t)
    return out.reshape(batch, *([1] * (len(broadcast_shape) - 1)))


class GaussianDiffusion(nn.Module):
    """Forward process + parametrisation algebra for DDPM-style diffusion."""

    # Schedule buffers (registered below); annotated so the type checker treats
    # them as tensors rather than the generic ``Tensor | Module`` of __getattr__.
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

    @property
    def prediction_type(self) -> str:
        return self.config.prediction_type

    # -- forward process ---------------------------------------------------
    def q_sample(
        self, x_start: Tensor, t: Tensor, noise: Optional[Tensor] = None
    ) -> Tensor:
        """Sample ``x_t ~ q(x_t | x_0)`` for each timestep in ``t``."""
        if noise is None:
            noise = torch.randn_like(x_start)
        sqrt_acp = extract(self.sqrt_alphas_cumprod, t, x_start.shape)
        sqrt_om = extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape)
        return sqrt_acp * x_start + sqrt_om * noise

    # -- parametrisation algebra ------------------------------------------
    def predict_start_from_noise(self, x_t: Tensor, t: Tensor, noise: Tensor) -> Tensor:
        sqrt_acp = extract(self.sqrt_alphas_cumprod, t, x_t.shape)
        sqrt_om = extract(self.sqrt_one_minus_alphas_cumprod, t, x_t.shape)
        return (x_t - sqrt_om * noise) / sqrt_acp

    def predict_noise_from_start(self, x_t: Tensor, t: Tensor, x0: Tensor) -> Tensor:
        sqrt_acp = extract(self.sqrt_alphas_cumprod, t, x_t.shape)
        sqrt_om = extract(self.sqrt_one_minus_alphas_cumprod, t, x_t.shape)
        return (x_t - sqrt_acp * x0) / sqrt_om

    def get_velocity(self, x_start: Tensor, noise: Tensor, t: Tensor) -> Tensor:
        """v-parametrisation target (Salimans & Ho, 2022)."""
        sqrt_acp = extract(self.sqrt_alphas_cumprod, t, x_start.shape)
        sqrt_om = extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape)
        return sqrt_acp * noise - sqrt_om * x_start

    def predict_start_from_v(self, x_t: Tensor, t: Tensor, v: Tensor) -> Tensor:
        sqrt_acp = extract(self.sqrt_alphas_cumprod, t, x_t.shape)
        sqrt_om = extract(self.sqrt_one_minus_alphas_cumprod, t, x_t.shape)
        return sqrt_acp * x_t - sqrt_om * v

    def to_x0_eps(
        self, model_output: Tensor, x_t: Tensor, t: Tensor
    ) -> Tuple[Tensor, Tensor]:
        """Convert a raw model prediction into ``(x0, epsilon)``.

        This is the single place that knows about ``prediction_type``; samplers
        stay agnostic.
        """
        if self.prediction_type == "epsilon":
            eps = model_output
            x0 = self.predict_start_from_noise(x_t, t, eps)
        elif self.prediction_type == "sample":
            x0 = model_output
            eps = self.predict_noise_from_start(x_t, t, x0)
        elif self.prediction_type == "v_prediction":
            x0 = self.predict_start_from_v(x_t, t, model_output)
            eps = self.predict_noise_from_start(x_t, t, x0)
        else:  # pragma: no cover - guarded by DiffusionConfig
            raise ValueError(self.prediction_type)
        return x0, eps

    def target_for(self, x_start: Tensor, noise: Tensor, t: Tensor) -> Tensor:
        """The regression target a denoiser should match at ``t``."""
        if self.prediction_type == "epsilon":
            return noise
        if self.prediction_type == "sample":
            return x_start
        return self.get_velocity(x_start, noise, t)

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
        target = self.target_for(x_start, noise, t)
        return F.mse_loss(prediction, target)
