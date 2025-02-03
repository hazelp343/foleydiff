"""Minimal WAV reading/writing built on the standard-library ``wave`` module.

Staying on ``wave`` + NumPy means audio I/O adds no third-party dependency. Only
16-bit PCM is handled, which is all the examples and tests need; richer formats
are a job for the optional ``soundfile`` extra.
"""

from __future__ import annotations

import wave
from pathlib import Path
from typing import Tuple, Union

import numpy as np
import torch
from torch import Tensor

PathLike = Union[str, Path]
_INT16_MAX = 32767.0


def _to_numpy(waveform: Union[Tensor, np.ndarray]) -> np.ndarray:
    if isinstance(waveform, Tensor):
        waveform = waveform.detach().cpu().numpy()
    return np.asarray(waveform, dtype=np.float32)


def save_wav(
    path: PathLike,
    waveform: Union[Tensor, np.ndarray],
    sample_rate: int,
) -> None:
    """Write a float waveform in ``[-1, 1]`` to a 16-bit PCM WAV file.

    Accepts shape ``(samples,)`` for mono or ``(channels, samples)``.
    """
    array = _to_numpy(waveform)
    if array.ndim == 1:
        array = array[None, :]
    if array.ndim != 2:
        raise ValueError("waveform must be 1-D or 2-D (channels, samples)")

    clipped = np.clip(array, -1.0, 1.0)
    pcm = (clipped * _INT16_MAX).astype("<i2")
    interleaved = pcm.T.reshape(-1)  # (samples, channels) -> flat

    with wave.open(str(path), "wb") as fh:
        fh.setnchannels(array.shape[0])
        fh.setsampwidth(2)
        fh.setframerate(sample_rate)
        fh.writeframes(interleaved.tobytes())


def load_wav(path: PathLike) -> Tuple[Tensor, int]:
    """Read a 16-bit PCM WAV file into ``(channels, samples)`` float audio."""
    with wave.open(str(path), "rb") as fh:
        if fh.getsampwidth() != 2:
            raise ValueError("only 16-bit PCM WAV files are supported")
        channels = fh.getnchannels()
        sample_rate = fh.getframerate()
        raw = fh.readframes(fh.getnframes())

    pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / _INT16_MAX
    pcm = pcm.reshape(-1, channels).T  # (channels, samples)
    return torch.from_numpy(np.ascontiguousarray(pcm)), sample_rate
