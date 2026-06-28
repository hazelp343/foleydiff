from __future__ import annotations

import pytest

from foleydiff.config import (
    AutoencoderConfig,
    DiffusionConfig,
    MelConfig,
    PipelineConfig,
    UNetConfig,
)
from foleydiff.exceptions import ConfigError


def test_mel_config_defaults():
    cfg = MelConfig()
    assert cfg.n_freqs == cfg.n_fft // 2 + 1


def test_mel_config_rejects_supernyquist_fmax():
    with pytest.raises(ConfigError):
        MelConfig(sample_rate=16000, f_max=9000)


def test_diffusion_config_rejects_bad_prediction_type():
    with pytest.raises(ConfigError):
        DiffusionConfig(prediction_type="banana")


def test_unet_config_requires_divisible_heads():
    with pytest.raises(ConfigError):
        UNetConfig(base_channels=10, num_heads=4)


def test_autoencoder_downscale_factor():
    cfg = AutoencoderConfig(channel_multipliers=(1, 2, 4))
    assert cfg.downscale_factor == 4


def test_pipeline_config_cross_validates_channels():
    with pytest.raises(ConfigError):
        PipelineConfig(
            autoencoder=AutoencoderConfig(latent_channels=8),
            unet=UNetConfig(in_channels=4),
        )


def test_pipeline_config_to_dict_roundtrips_keys():
    data = PipelineConfig().to_dict()
    assert {"mel", "autoencoder", "unet", "diffusion", "text_encoder"} <= set(data)
