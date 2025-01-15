from __future__ import annotations

import torch
from torch import nn

from foleydiff.utils import (
    count_parameters,
    default,
    exists,
    resolve_device,
    round_to_multiple,
    seed_everything,
)


def test_exists_and_default():
    assert exists(0) is True
    assert exists(None) is False
    assert default(None, 5) == 5
    assert default(3, 5) == 3


def test_seed_everything_is_reproducible():
    seed_everything(123)
    a = torch.randn(4)
    seed_everything(123)
    b = torch.randn(4)
    assert torch.equal(a, b)


def test_round_to_multiple():
    assert round_to_multiple(5, 4) == 8
    assert round_to_multiple(8, 4) == 8
    assert round_to_multiple(1, 8) == 8


def test_round_to_multiple_rejects_nonpositive():
    import pytest

    with pytest.raises(ValueError):
        round_to_multiple(5, 0)


def test_count_parameters():
    module = nn.Linear(4, 3)  # 4*3 weights + 3 bias = 15
    assert count_parameters(module) == 15


def test_resolve_device_defaults_to_cpu_or_cuda():
    device = resolve_device("cpu")
    assert device.type == "cpu"
    # Without an argument we still get a valid device object.
    assert resolve_device().type in {"cpu", "cuda"}
