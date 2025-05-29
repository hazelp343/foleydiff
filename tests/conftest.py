"""Shared pytest fixtures."""

from __future__ import annotations

import pytest
import torch

from foleydiff import TextToAudioPipeline
from foleydiff.presets import get_preset


@pytest.fixture(autouse=True)
def _seed() -> None:
    """Make every test deterministic."""
    torch.manual_seed(0)


@pytest.fixture()
def tiny_config():
    return get_preset("tiny")


@pytest.fixture()
def pipeline(tiny_config) -> TextToAudioPipeline:
    return TextToAudioPipeline(tiny_config)
