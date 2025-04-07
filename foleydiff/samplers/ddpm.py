"""Ancestral DDPM sampler (Ho et al., 2020).

Walks the full training schedule one step at a time, adding the posterior noise
at every step except the last. It is the slow-but-faithful reference path; for
fast inference use :class:`~foleydiff.samplers.ddim.DDIMSampler`.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
from torch import Tensor, nn

from ..diffusion import GaussianDiffusion
from .base import Sampler, guided_prediction, register_sampler


@register_sampler("ddpm")
class DDPMSampler(Sampler):
    """Stochastic ancestral sampler using every training timestep."""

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

        for t in range(diffusion.num_timesteps - 1, -1, -1):
            t_batch = self._timestep_batch(t, batch, device)
            output = guided_prediction(
                model, x, t_batch, context, uncond_context, guidance_scale
            )
            _, eps = diffusion.to_x0_eps(output, x, t_batch)

            beta_t = diffusion.betas[t]
            alpha_t = 1.0 - beta_t
            sqrt_one_minus = diffusion.sqrt_one_minus_alphas_cumprod[t]
            mean = (x - beta_t / sqrt_one_minus * eps) / torch.sqrt(alpha_t)

            if t > 0:
                noise = torch.randn(shape, generator=generator, device=device)
                x = mean + torch.sqrt(diffusion.posterior_variance[t]) * noise
            else:
                x = mean
        return x
