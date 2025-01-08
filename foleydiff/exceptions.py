"""Exception hierarchy for foleydiff.

Keeping a small, explicit set of error types makes it easy for callers to
distinguish "you held the library wrong" (``ConfigError``) from "the maths
disagreed" (``ShapeError``) without parsing strings.
"""

from __future__ import annotations


class FoleydiffError(Exception):
    """Base class for every error raised by foleydiff."""


class ConfigError(FoleydiffError):
    """Raised when a configuration value is missing or inconsistent."""


class ShapeError(FoleydiffError):
    """Raised when a tensor does not have the rank/shape an op expects."""


class VocoderError(FoleydiffError):
    """Raised when waveform reconstruction cannot proceed."""
