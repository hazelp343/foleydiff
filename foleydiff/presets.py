"""Named configuration presets.

``tiny`` is sized for tests, smoke-runs and CI -- a few hundred-thousand
parameters that build and sample in well under a second on CPU. ``small`` is
the default research-scale configuration.
"""

from __future__ import annotations

from typing import Callable, Dict

from .config import (
    AutoencoderConfig,
    DiffusionConfig,
    MelConfig,
    PipelineConfig,
    TextEncoderConfig,
    UNetConfig,
)


def _tiny() -> PipelineConfig:
    return PipelineConfig(
        mel=MelConfig(n_fft=256, hop_length=64, win_length=256, n_mels=32),
        autoencoder=AutoencoderConfig(
            n_mels=32, hidden_channels=16, latent_channels=4, channel_multipliers=(1, 2)
        ),
        unet=UNetConfig(
            in_channels=4,
            base_channels=16,
            channel_multipliers=(1, 2),
            attention_resolutions=(2,),
            context_dim=32,
            num_heads=4,
        ),
        text_encoder=TextEncoderConfig(
            vocab_size=1024, embed_dim=32, max_tokens=32, n_layers=1
        ),
        diffusion=DiffusionConfig(num_train_timesteps=200),
        default_steps=10,
        default_guidance_scale=1.0,
    )


def _small() -> PipelineConfig:
    return PipelineConfig()


_PRESETS: Dict[str, Callable[[], PipelineConfig]] = {
    "tiny": _tiny,
    "small": _small,
}


def list_presets() -> tuple[str, ...]:
    """Names of every available preset."""
    return tuple(_PRESETS)


def get_preset(name: str) -> PipelineConfig:
    """Return a fresh :class:`PipelineConfig` for ``name``."""
    if name not in _PRESETS:
        raise KeyError(f"unknown preset {name!r}; choose from {list_presets()}")
    return _PRESETS[name]()
