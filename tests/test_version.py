from __future__ import annotations

import foleydiff


def test_version_is_exposed():
    assert isinstance(foleydiff.__version__, str)
    parts = foleydiff.__version__.split(".")
    assert len(parts) == 3
    assert all(p.isdigit() for p in parts)
