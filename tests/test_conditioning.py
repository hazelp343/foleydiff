from __future__ import annotations

import torch

from foleydiff.conditioning.text import HashingTextEncoder, _stable_hash
from foleydiff.config import TextEncoderConfig


def test_tokenize_is_stable_and_bounded():
    enc = HashingTextEncoder(TextEncoderConfig(vocab_size=256, max_tokens=8))
    ids = enc.tokenize("Rain on a Tin Roof!")
    assert ids == enc.tokenize("rain on a tin roof")
    assert all(1 <= i <= 256 for i in ids)


def test_tokenize_truncates_to_max_tokens():
    enc = HashingTextEncoder(TextEncoderConfig(max_tokens=3))
    assert len(enc.tokenize("a b c d e f")) == 3


def test_empty_prompt_yields_null_token():
    enc = HashingTextEncoder()
    assert enc.tokenize("") == [0]


def test_forward_shape_and_batch_padding():
    enc = HashingTextEncoder(TextEncoderConfig(embed_dim=32, num_heads=4, n_layers=1))
    out = enc.encode(["a dog barking", "rain"])
    assert out.shape[0] == 2
    assert out.shape[2] == 32
    assert torch.isfinite(out).all()


def test_stable_hash_is_deterministic():
    assert _stable_hash("thunder", 1000) == _stable_hash("thunder", 1000)
