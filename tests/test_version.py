from __future__ import annotations

import foleydiff


def test_version_is_exposed():
    assert isinstance(foleydiff.__version__, str)
    parts = foleydiff.__version__.split(".")
    assert len(parts) == 3
    assert all(p.isdigit() for p in parts)


def test_public_api_present():
    for name in ("TextToAudioPipeline", "GaussianDiffusion", "UNet1D", "DDIMSampler"):
        assert hasattr(foleydiff, name)
