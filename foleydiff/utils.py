"""Small, dependency-light helpers shared across the package."""

from __future__ import annotations

import random
from typing import Optional, TypeVar

import numpy as np
import torch

T = TypeVar("T")


def exists(value: Optional[T]) -> bool:
    """Return ``True`` when ``value`` is not ``None``."""
    return value is not None


def default(value: Optional[T], fallback: T) -> T:
    """Return ``value`` if it is not ``None`` else ``fallback``."""
    return value if value is not None else fallback


def seed_everything(seed: int) -> int:
    """Seed Python, NumPy and torch RNGs so a run is reproducible.

    Returns the seed so it can be logged by the caller.
    """
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    torch.manual_seed(seed)
    if torch.cuda.is_available():  # pragma: no cover - depends on hardware
        torch.cuda.manual_seed_all(seed)
    return seed


def resolve_device(device: Optional[str] = None) -> torch.device:
    """Resolve a device string, falling back to CUDA when available."""
    if device is not None:
        return torch.device(device)
    if torch.cuda.is_available():  # pragma: no cover - depends on hardware
        return torch.device("cuda")
    return torch.device("cpu")


def count_parameters(module: torch.nn.Module, trainable_only: bool = True) -> int:
    """Count the parameters of a module, optionally only trainable ones."""
    params = module.parameters()
    if trainable_only:
        return sum(p.numel() for p in params if p.requires_grad)
    return sum(p.numel() for p in params)


def round_to_multiple(value: int, multiple: int) -> int:
    """Round ``value`` up to the nearest multiple of ``multiple``."""
    if multiple <= 0:
        raise ValueError("multiple must be positive")
    return ((value + multiple - 1) // multiple) * multiple
