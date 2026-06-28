"""Sampler interface, registry and the classifier-free-guidance helper.

A *sampler* turns pure noise into a clean latent by repeatedly querying a
denoiser. All samplers share the guidance machinery defined here and only
differ in their per-step update rule.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable, Dict, Optional, Tuple, Type

import torch
from torch import Tensor, nn

from ..diffusion import GaussianDiffusion

_REGISTRY: Dict[str, Type["Sampler"]] = {}


def register_sampler(name: str) -> Callable[[Type["Sampler"]], Type["Sampler"]]:
    """Class decorator that records a sampler under ``name``."""

    def wrap(cls: Type["Sampler"]) -> Type["Sampler"]:
        _REGISTRY[name] = cls
        cls.name = name
        return cls

    return wrap


def get_sampler(name: str, **kwargs: object) -> "Sampler":
    """Instantiate a registered sampler by name."""
    if name not in _REGISTRY:
        raise KeyError(f"unknown sampler {name!r}; have {sorted(_REGISTRY)}")
    return _REGISTRY[name](**kwargs)  # type: ignore[call-arg]


def available_samplers() -> Tuple[str, ...]:
    return tuple(sorted(_REGISTRY))


def guided_prediction(
    model: nn.Module,
    x: Tensor,
    t: Tensor,
    context: Optional[Tensor],
    uncond_context: Optional[Tensor],
    guidance_scale: float,
) -> Tensor:
    """Run the model with optional classifier-free guidance.

    With ``guidance_scale <= 1`` or no unconditional context this is a plain
    forward pass; otherwise the conditional and unconditional predictions are
    linearly extrapolated.
    """
    if guidance_scale <= 1.0 or uncond_context is None:
        return model(x, t, context)
    cond = model(x, t, context)
    uncond = model(x, t, uncond_context)
    return uncond + guidance_scale * (cond - uncond)


class Sampler(ABC):
    """Base class for reverse-process samplers."""

    name: str = "base"

    def _timestep_batch(self, value: int, batch: int, device: torch.device) -> Tensor:
        return torch.full((batch,), value, dtype=torch.long, device=device)

    @abstractmethod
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
        """Generate a latent of ``shape`` by reversing the diffusion process."""
        raise NotImplementedError
