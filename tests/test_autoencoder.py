from __future__ import annotations

import torch

from foleydiff.config import AutoencoderConfig
from foleydiff.models.autoencoder import AudioAutoencoder, DiagonalGaussian


def _ae():
    return AudioAutoencoder(
        AutoencoderConfig(
            n_mels=32, hidden_channels=16, latent_channels=4, channel_multipliers=(1, 2)
        )
    )


def test_encode_produces_expected_latent_length():
    ae = _ae()
    mel = torch.randn(2, 32, 16)
    posterior = ae.encode(mel)
    assert isinstance(posterior, DiagonalGaussian)
    assert posterior.mean.shape == (2, 4, 8)  # downscale of 2


def test_decode_recovers_input_length():
    ae = _ae()
    mel = torch.randn(2, 32, 16)
    recon, posterior = ae(mel)
    assert recon.shape == mel.shape
    assert torch.isfinite(recon).all()


def test_non_divisible_length_is_padded():
    ae = _ae()
    mel = torch.randn(1, 32, 15)
    posterior = ae.encode(mel)
    # 15 frames padded up to 16, latent length = 8.
    assert posterior.mean.shape[-1] == 8


def test_diagonal_gaussian_kl_non_negative_at_mode():
    params = torch.cat([torch.randn(2, 4, 8), torch.zeros(2, 4, 8)], dim=1)
    gaussian = DiagonalGaussian(params)
    assert gaussian.kl() >= 0
    assert torch.equal(gaussian.mode(), gaussian.mean)


def test_sample_is_reproducible_with_generator():
    params = torch.randn(1, 8, 8)
    gaussian = DiagonalGaussian(params)
    g1 = torch.Generator().manual_seed(1)
    g2 = torch.Generator().manual_seed(1)
    assert torch.allclose(gaussian.sample(g1), gaussian.sample(g2))
