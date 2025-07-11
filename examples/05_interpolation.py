"""Latent interpolation: morph between two random latents with slerp.

    python examples/05_interpolation.py

Spherical interpolation in latent space gives smoother transitions than a naive
linear blend, which is handy for sound-design sweeps.
"""

import torch

from foleydiff import MelSpectrogram, TextToAudioPipeline, save_wav
from foleydiff.presets import get_preset


def main() -> None:
    torch.manual_seed(0)
    pipe = TextToAudioPipeline(get_preset("tiny"))

    shape = (1, pipe.config.autoencoder.latent_channels, 32)
    z0, z1 = torch.randn(shape), torch.randn(shape)

    for i, alpha in enumerate(torch.linspace(0.0, 1.0, 5)):
        z = TextToAudioPipeline.slerp(z0, z1, float(alpha))
        mel = MelSpectrogram.decompress(pipe.autoencoder.decode(z))
        wav = pipe.vocoder(mel)
        save_wav(f"interp_{i}.wav", wav[0], pipe.config.mel.sample_rate)
        print(f"alpha={float(alpha):.2f} -> interp_{i}.wav")


if __name__ == "__main__":
    main()
