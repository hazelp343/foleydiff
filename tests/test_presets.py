from __future__ import annotations

import pytest

from foleydiff.config import PipelineConfig
from foleydiff.presets import get_preset, list_presets


def test_presets_listed():
    assert {"tiny", "small"} <= set(list_presets())


@pytest.mark.parametrize("name", list_presets())
def test_preset_returns_valid_config(name):
    config = get_preset(name)
    assert isinstance(config, PipelineConfig)
    # Cross-field invariants are enforced by PipelineConfig.__post_init__.
    assert config.unet.in_channels == config.autoencoder.latent_channels


def test_get_preset_is_fresh_each_call():
    a = get_preset("tiny")
    b = get_preset("tiny")
    assert a is not b


def test_unknown_preset_raises():
    with pytest.raises(KeyError):
        get_preset("enormous")
