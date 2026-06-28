"""Noise (beta) schedules for the forward diffusion process.

Every schedule returns a 1-D tensor of ``betas`` in ``(0, 1)`` with length
``num_timesteps``. Downstream code turns these into the ``alpha`` quantities it
actually samples with.
"""

from __future__ import annotations

import math
from typing import Callable, Dict

import torch

__all__ = ["make_beta_schedule", "available_schedules"]


def _linear(num_timesteps: int, beta_start: float, beta_end: float) -> torch.Tensor:
    return torch.linspace(beta_start, beta_end, num_timesteps, dtype=torch.float64)


def _scaled_linear(num_timesteps: int, beta_start: float, beta_end: float) -> torch.Tensor:
    # The "scaled linear" schedule popularised by latent diffusion: linear in the
    # square root of beta, which spends more steps near the clean-signal end.
    return (
        torch.linspace(beta_start**0.5, beta_end**0.5, num_timesteps, dtype=torch.float64)
        ** 2
    )


def _cosine(num_timesteps: int, beta_start: float, beta_end: float) -> torch.Tensor:
    # Nichol & Dhariwal (2021). beta_start/beta_end are ignored on purpose; the
    # cosine schedule derives betas from the alpha-bar curve directly.
    steps = num_timesteps + 1
    s = 0.008
    t = torch.linspace(0, num_timesteps, steps, dtype=torch.float64) / num_timesteps
    alphas_cumprod = torch.cos((t + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clamp(betas, max=0.999)


def _sigmoid(num_timesteps: int, beta_start: float, beta_end: float) -> torch.Tensor:
    betas = torch.linspace(-6, 6, num_timesteps, dtype=torch.float64)
    return torch.sigmoid(betas) * (beta_end - beta_start) + beta_start


_SCHEDULES: Dict[str, Callable[[int, float, float], torch.Tensor]] = {
    "linear": _linear,
    "scaled_linear": _scaled_linear,
    "cosine": _cosine,
    "sigmoid": _sigmoid,
}


def available_schedules() -> tuple[str, ...]:
    """Return the names of every registered beta schedule."""
    return tuple(_SCHEDULES)


def make_beta_schedule(
    name: str,
    num_timesteps: int,
    beta_start: float = 0.00085,
    beta_end: float = 0.012,
) -> torch.Tensor:
    """Build a beta schedule by name.

    Args:
        name: One of :func:`available_schedules`.
        num_timesteps: Number of diffusion steps.
        beta_start: Smallest beta (ignored by the cosine schedule).
        beta_end: Largest beta (ignored by the cosine schedule).

    Returns:
        A ``float32`` tensor of shape ``(num_timesteps,)``.
    """
    if name not in _SCHEDULES:
        raise ValueError(f"unknown schedule {name!r}; choose from {available_schedules()}")
    if num_timesteps <= 0:
        raise ValueError("num_timesteps must be positive")
    betas = _SCHEDULES[name](num_timesteps, beta_start, beta_end)
    return betas.to(torch.float32)
