"""foleydiff: compact latent-diffusion text-to-audio & sound-effect generation.

The public API is intentionally small. The usual entry point is
:class:`TextToAudioPipeline`; the lower-level pieces (diffusion process,
denoiser, autoencoder, samplers) are exported for users who want to assemble or
train their own variants.
"""

from __future__ import annotations

from .audio.griffinlim import GriffinLimVocoder, griffin_lim
from .audio.io import load_wav, save_wav
from .audio.mel import MelSpectrogram
from .conditioning.text import HashingTextEncoder
from .config import (
    AutoencoderConfig,
    DiffusionConfig,
    MelConfig,
    PipelineConfig,
    TextEncoderConfig,
    UNetConfig,
)
from .diffusion import GaussianDiffusion
from .models.autoencoder import AudioAutoencoder
from .models.unet1d import UNet1D
from .pipeline import TextToAudioPipeline
from .presets import get_preset, list_presets
from .samplers import DDIMSampler, DDPMSampler, available_samplers, get_sampler
from .schedules import available_schedules, make_beta_schedule
from .utils import seed_everything
from .version import __version__

__all__ = [
    "__version__",
    # high level
    "TextToAudioPipeline",
    "get_preset",
    "list_presets",
    # configs
    "PipelineConfig",
    "MelConfig",
    "AutoencoderConfig",
    "UNetConfig",
    "DiffusionConfig",
    "TextEncoderConfig",
    # core components
    "GaussianDiffusion",
    "UNet1D",
    "AudioAutoencoder",
    "HashingTextEncoder",
    "MelSpectrogram",
    "GriffinLimVocoder",
    "griffin_lim",
    # samplers
    "DDIMSampler",
    "DDPMSampler",
    "get_sampler",
    "available_samplers",
    # schedules & utils
    "make_beta_schedule",
    "available_schedules",
    "seed_everything",
    "load_wav",
    "save_wav",
]
