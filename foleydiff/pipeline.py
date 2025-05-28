"""The user-facing text-to-audio pipeline.

:class:`TextToAudioPipeline` wires the text encoder, latent diffusion model,
autoencoder and vocoder into a single ``generate`` call. With the default
(random-init) weights the output is, of course, noise-like -- the point of the
library is the *machinery*: train the components, or load weights, and the same
pipeline produces real audio.
"""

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
        self.mel = MelSpectrogram(self.config.mel).to(self.device)
        self.autoencoder = AudioAutoencoder(self.config.autoencoder).to(self.device)
        self.unet = UNet1D(self.config.unet).to(self.device)
        self.diffusion = GaussianDiffusion(self.config.diffusion).to(self.device)
        self.text_encoder = HashingTextEncoder(self.config.text_encoder).to(self.device)
        self.vocoder = GriffinLimVocoder(self.config.mel).to(self.device)
        self.eval()

    # -- lifecycle --------------------------------------------------------
    def eval(self) -> "TextToAudioPipeline":
        for module in (self.autoencoder, self.unet, self.text_encoder):
            module.eval()
        return self

    def to(self, device: str) -> "TextToAudioPipeline":
        self.device = resolve_device(device)
        for module in (
            self.mel,
            self.autoencoder,
            self.unet,
            self.diffusion,
            self.text_encoder,
            self.vocoder,
        ):
            module.to(self.device)
        return self

    def num_parameters(self) -> int:
        """Total trainable parameters across the generative components."""
        return sum(
            count_parameters(m) for m in (self.autoencoder, self.unet, self.text_encoder)
        )

    # -- helpers ----------------------------------------------------------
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

    # -- generation -------------------------------------------------------
    @torch.no_grad()
    def generate(
        self,
        prompt: Prompts,
        *,
        seconds: float = 4.0,
        steps: Optional[int] = None,
        guidance_scale: Optional[float] = None,
        sampler: str = "ddim",
        eta: float = 0.0,
        seed: Optional[int] = None,
    ) -> Tensor:
        """Generate a waveform for one or more prompts.

        Returns a 1-D tensor for a single string prompt, otherwise a
        ``(batch, samples)`` tensor.
        """
        single = isinstance(prompt, str)
        if isinstance(prompt, str):
            prompts: List[str] = [prompt]
        else:
            prompts = list(prompt)
        if not prompts:
            raise ValueError("at least one prompt is required")

        steps = steps if steps is not None else self.config.default_steps
        guidance_scale = (
            guidance_scale
            if guidance_scale is not None
            else self.config.default_guidance_scale
        )
        batch = len(prompts)
        frames = self._frames_for(seconds)
        latent_t = self.autoencoder.latent_length(frames)
        target_samples = int(seconds * self.config.mel.sample_rate)

        context = self.text_encoder.encode(prompts)
        uncond_context = (
            self.text_encoder.encode([""] * batch) if guidance_scale > 1.0 else None
        )

        # One generator drives both the sampler and the vocoder's phase init, so
        # the same seed reproduces the same waveform end to end.
        generator = self._make_generator(seed)
        sampler_kwargs = {"eta": eta} if sampler == "ddim" else {}
        engine = get_sampler(sampler, **sampler_kwargs)
        shape = (batch, self.config.autoencoder.latent_channels, latent_t)
        latent = engine.sample(
            self.unet,
            self.diffusion,
            shape,
            context=context,
            uncond_context=uncond_context,
            guidance_scale=guidance_scale,
            num_steps=steps,
            generator=generator,
            device=self.device,
        )

        log_mel = self.autoencoder.decode(latent, length=frames)
        mel_power = MelSpectrogram.decompress(log_mel)
        waveform = self.vocoder(mel_power, length=target_samples, generator=generator)
        return waveform[0] if single else waveform

    # -- analysis / editing ----------------------------------------------
    @torch.no_grad()
    def encode_audio(self, waveform: Tensor) -> Tensor:
        """Encode a waveform ``(batch, samples)`` into the diffusion latent."""
        if waveform.ndim == 1:
            waveform = waveform[None, :]
        mel = self.mel(waveform.to(self.device))
        posterior = self.autoencoder.encode(MelSpectrogram.compress(mel))
        return posterior.mode()

    @staticmethod
    def slerp(a: Tensor, b: Tensor, alpha: float) -> Tensor:
        """Spherical linear interpolation between two latents."""
        a_flat, b_flat = a.flatten(), b.flatten()
        dot = torch.dot(a_flat, b_flat) / (a_flat.norm() * b_flat.norm() + 1e-8)
        omega = torch.acos(torch.clamp(dot, -1.0, 1.0))
        if omega.abs() < 1e-4:
            return torch.lerp(a, b, alpha)
        sin_omega = torch.sin(omega)
        return (
            torch.sin((1 - alpha) * omega) / sin_omega * a
            + torch.sin(alpha * omega) / sin_omega * b
        )
