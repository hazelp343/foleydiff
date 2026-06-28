"""Typed configuration objects for every component.

Configs are plain dataclasses so they are trivial to construct, serialise and
diff. Validation happens in ``__post_init__`` and raises :class:`ConfigError`
with a message that names the offending field.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Tuple

from .exceptions import ConfigError


@dataclass
class MelConfig:
    """Parameters for the mel-spectrogram front end."""

    sample_rate: int = 16000
    n_fft: int = 1024
    hop_length: int = 256
    win_length: int = 0  # 0 -> default to n_fft
    n_mels: int = 64
    f_min: float = 0.0
    f_max: float = 8000.0
    power: float = 1.0
    norm: str = "slaney"
    mel_scale: str = "htk"

    def __post_init__(self) -> None:
        if self.win_length <= 0:
            self.win_length = self.n_fft
        if self.n_fft <= 0 or self.hop_length <= 0:
            raise ConfigError("n_fft and hop_length must be positive")
        if self.win_length > self.n_fft:
            raise ConfigError("win_length cannot exceed n_fft")
        if self.f_max <= self.f_min:
            raise ConfigError("f_max must be greater than f_min")
        if self.f_max > self.sample_rate / 2:
            raise ConfigError("f_max cannot exceed the Nyquist frequency")
        if self.mel_scale not in ("htk", "slaney"):
            raise ConfigError("mel_scale must be 'htk' or 'slaney'")

    @property
    def n_freqs(self) -> int:
        """Number of frequency bins produced by the STFT."""
        return self.n_fft // 2 + 1


@dataclass
class AutoencoderConfig:
    """Shape of the mel <-> latent autoencoder."""

    n_mels: int = 64
    hidden_channels: int = 64
    latent_channels: int = 8
    channel_multipliers: Tuple[int, ...] = (1, 2)
    num_res_blocks: int = 1
    scale_factor: float = 1.0

    def __post_init__(self) -> None:
        if self.latent_channels <= 0:
            raise ConfigError("latent_channels must be positive")
        if not self.channel_multipliers:
            raise ConfigError("channel_multipliers must not be empty")

    @property
    def downscale_factor(self) -> int:
        """How much the time axis shrinks between mel and latent."""
        return 2 ** (len(self.channel_multipliers) - 1)


@dataclass
class UNetConfig:
    """Shape of the 1D denoising U-Net."""

    in_channels: int = 8
    base_channels: int = 64
    channel_multipliers: Tuple[int, ...] = (1, 2, 2)
    num_res_blocks: int = 1
    attention_resolutions: Tuple[int, ...] = (2,)
    context_dim: int = 64
    num_heads: int = 4
    dropout: float = 0.0

    def __post_init__(self) -> None:
        if self.base_channels % self.num_heads != 0:
            raise ConfigError("base_channels must be divisible by num_heads")
        if not 0.0 <= self.dropout < 1.0:
            raise ConfigError("dropout must be in [0, 1)")


@dataclass
class DiffusionConfig:
    """Forward/reverse process hyper-parameters."""

    num_train_timesteps: int = 1000
    beta_schedule: str = "scaled_linear"
    beta_start: float = 0.00085
    beta_end: float = 0.012
    prediction_type: str = "epsilon"

    def __post_init__(self) -> None:
        valid = {"epsilon", "v_prediction", "sample"}
        if self.prediction_type not in valid:
            raise ConfigError(f"prediction_type must be one of {sorted(valid)}")
        if self.beta_end <= self.beta_start:
            raise ConfigError("beta_end must be greater than beta_start")


@dataclass
class TextEncoderConfig:
    """Hashing text encoder shape."""

    vocab_size: int = 4096
    embed_dim: int = 64
    max_tokens: int = 64
    n_layers: int = 2
    num_heads: int = 4

    def __post_init__(self) -> None:
        if self.embed_dim % self.num_heads != 0:
            raise ConfigError("embed_dim must be divisible by num_heads")


@dataclass
class PipelineConfig:
    """Bundle of every sub-config plus generation defaults."""

    mel: MelConfig = field(default_factory=MelConfig)
    autoencoder: AutoencoderConfig = field(default_factory=AutoencoderConfig)
    unet: UNetConfig = field(default_factory=UNetConfig)
    diffusion: DiffusionConfig = field(default_factory=DiffusionConfig)
    text_encoder: TextEncoderConfig = field(default_factory=TextEncoderConfig)
    default_steps: int = 50
    default_guidance_scale: float = 3.0

    def __post_init__(self) -> None:
        if self.unet.in_channels != self.autoencoder.latent_channels:
            raise ConfigError(
                "unet.in_channels must match autoencoder.latent_channels "
                f"({self.unet.in_channels} != {self.autoencoder.latent_channels})"
            )
        if self.unet.context_dim != self.text_encoder.embed_dim:
            raise ConfigError(
                "unet.context_dim must match text_encoder.embed_dim "
                f"({self.unet.context_dim} != {self.text_encoder.embed_dim})"
            )
        if self.autoencoder.n_mels != self.mel.n_mels:
            raise ConfigError("autoencoder.n_mels must match mel.n_mels")

    def to_dict(self) -> Dict[str, Any]:
        """Serialise the whole config to a nested ``dict``."""
        return asdict(self)
