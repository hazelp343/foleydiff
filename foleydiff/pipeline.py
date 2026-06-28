"""The user-facing text-to-audio pipeline."""

from __future__ import annotations

from typing import List, Optional, Sequence, Union

import torch
from torch import Tensor

from .audio.griffinlim import GriffinLimVocoder
from .audio.mel import MelSpectrogram
from .conditioning.text import HashingTextEncoder
from .config import PipelineConfig
from .diffusion import GaussianDiffusion
from .models.autoencoder import AudioAutoencoder
from .models.unet1d import UNet1D
from .samplers.base import get_sampler
from .utils import count_parameters, resolve_device, round_to_multiple

Prompts = Union[str, Sequence[str]]


class TextToAudioPipeline:
    """End-to-end text/prompt -> waveform latent-diffusion pipeline."""

    def __init__(
        self, config: Optional[PipelineConfig] = None, *, device: Optional[str] = None
    ) -> None:
        self.config = config or PipelineConfig()
        self.device = resolve_device(device)
        self.autoencoder = AudioAutoencoder(self.config.autoencoder).to(self.device)
        self.unet = UNet1D(self.config.unet).to(self.device)
        self.diffusion = GaussianDiffusion(self.config.diffusion).to(self.device)
        self.text_encoder = HashingTextEncoder(self.config.text_encoder).to(self.device)
        self.vocoder = GriffinLimVocoder(self.config.mel).to(self.device)

    def num_parameters(self) -> int:
        """Total trainable parameters across the generative components."""
        return sum(
            count_parameters(m) for m in (self.autoencoder, self.unet, self.text_encoder)
        )

    def _frames_for(self, seconds: float) -> int:
        hop = self.config.mel.hop_length
        target_samples = int(seconds * self.config.mel.sample_rate)
        frames = 1 + target_samples // hop
        return round_to_multiple(
            max(frames, self.autoencoder.downscale), self.autoencoder.downscale
        )

    def _make_generator(self, seed: Optional[int]) -> Optional[torch.Generator]:
        if seed is None:
            return None
        generator = torch.Generator(device=self.device)
        generator.manual_seed(seed)
        return generator

    @torch.no_grad()
    def generate(
        self,
        prompt: Prompts,
        *,
        seconds: float = 4.0,
        steps: Optional[int] = None,
        sampler: str = "ddim",
        seed: Optional[int] = None,
    ) -> Tensor:
        """Generate a waveform for one or more prompts."""
        single = isinstance(prompt, str)
        if isinstance(prompt, str):
            prompts: List[str] = [prompt]
        else:
            prompts = list(prompt)

        steps = steps if steps is not None else self.config.default_steps
        batch = len(prompts)
        frames = self._frames_for(seconds)
        latent_t = self.autoencoder.latent_length(frames)
        target_samples = int(seconds * self.config.mel.sample_rate)

        context = self.text_encoder.encode(prompts)
        generator = self._make_generator(seed)
        engine = get_sampler(sampler)
        shape = (batch, self.config.autoencoder.latent_channels, latent_t)
        latent = engine.sample(
            self.unet,
            self.diffusion,
            shape,
            context=context,
            num_steps=steps,
            generator=generator,
            device=self.device,
        )

        log_mel = self.autoencoder.decode(latent, length=frames)
        mel_power = MelSpectrogram.decompress(log_mel)
        waveform = self.vocoder(mel_power, length=target_samples, generator=generator)
        return waveform[0] if single else waveform
