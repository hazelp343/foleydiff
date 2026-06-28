"""DDIM sampler (Song et al., 2021).

Generalised non-Markovian sampler that reaches good quality in far fewer steps
than DDPM. With ``eta=0`` it is fully deterministic (the same seed *and* the
same number of steps always yields the same audio); ``eta=1`` recovers the
stochastic DDPM behaviour.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch
from torch import Tensor, nn

from ..diffusion import GaussianDiffusion
from .base import Sampler, guided_prediction, register_sampler


def _respaced_timesteps(num_train: int, num_steps: int) -> List[int]:
    """Evenly spaced, strictly decreasing subset of training timesteps."""
    num_steps = max(1, min(num_steps, num_train))
    raw = torch.linspace(num_train - 1, 0, num_steps).round().long().tolist()
    deduped: List[int] = []
    for value in raw:
        if not deduped or value != deduped[-1]:
            deduped.append(int(value))
    return deduped


@register_sampler("ddim")
class DDIMSampler(Sampler):
    """Deterministic (or partially stochastic) accelerated sampler."""

    def __init__(self, eta: float = 0.0) -> None:
        if not 0.0 <= eta <= 1.0:
            raise ValueError("eta must be in [0, 1]")
        self.eta = eta

    @torch.no_grad()
    def sample(
        self,
        model: nn.Module,
        diffusion: GaussianDiffusion,
        shape: Tuple[int, ...],
        *,
        context: Optional[Tensor] = None,
        uncond_context: Optional[Tensor] = None,
        guidance_scale: float = 1.0,
        num_steps: Optional[int] = None,
        generator: Optional[torch.Generator] = None,
        device: Optional[torch.device] = None,
    ) -> Tensor:
        device = device or next(model.parameters()).device
        batch = shape[0]
        x = torch.randn(shape, generator=generator, device=device)

        steps = _respaced_timesteps(diffusion.num_timesteps, num_steps or 50)
        acp = diffusion.alphas_cumprod
        one = torch.ones((), device=acp.device)

        for i, t in enumerate(steps):
            t_next = steps[i + 1] if i + 1 < len(steps) else -1
            t_batch = self._timestep_batch(t, batch, device)
            output = guided_prediction(
                model, x, t_batch, context, uncond_context, guidance_scale
            )
            x0, eps = diffusion.to_x0_eps(output, x, t_batch)

            alpha_t = acp[t]
            alpha_next = acp[t_next] if t_next >= 0 else one
            sigma = (
                self.eta
                * torch.sqrt((1 - alpha_next) / (1 - alpha_t))
                * torch.sqrt(1 - alpha_t / alpha_next)
                if self.eta > 0 and t_next >= 0
                else torch.zeros((), device=device)
            )
            direction = torch.sqrt(torch.clamp(1 - alpha_next - sigma**2, min=0.0)) * eps
            x = torch.sqrt(alpha_next) * x0 + direction
            if self.eta > 0 and t_next >= 0:
                x = x + sigma * torch.randn(shape, generator=generator, device=device)
        return x
