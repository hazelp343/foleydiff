"""Analysis/synthesis round-trip: waveform -> mel -> waveform.

Demonstrates the mel front end and the Griffin-Lim vocoder without any diffusion.
A pure tone reconstructs cleanly because its magnitude is concentrated in one
band; broadband signals lose phase detail.

    python examples/04_mel_roundtrip.py
"""

import math

import torch

from foleydiff import GriffinLimVocoder, MelSpectrogram, save_wav
from foleydiff.config import MelConfig


def main() -> None:
    cfg = MelConfig(n_fft=512, hop_length=128, n_mels=64)
    analyze = MelSpectrogram(cfg)
    synth = GriffinLimVocoder(cfg, n_iter=48)

    n = cfg.sample_rate  # one second
    t = torch.arange(n) / cfg.sample_rate
    tone = 0.6 * torch.sin(2 * math.pi * 440.0 * t).unsqueeze(0)

    mel = analyze(tone)
    recon = synth(mel, length=n)

    save_wav("roundtrip_in.wav", tone, cfg.sample_rate)
    save_wav("roundtrip_out.wav", recon, cfg.sample_rate)
    error = (recon - tone).abs().mean().item()
    print(f"mel frames: {mel.shape[-1]}, mean abs error: {error:.4f}")


if __name__ == "__main__":
    main()
