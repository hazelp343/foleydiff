from __future__ import annotations

import pytest

from foleydiff.cli import main


def test_info_command(capsys):
    code = main(["info", "--preset", "tiny"])
    out = capsys.readouterr().out
    assert code == 0
    assert "beta schedule" in out
    assert "samplers" in out


def test_generate_command_writes_wav(tmp_path):
    out_path = tmp_path / "sfx.wav"
    code = main(
        [
            "generate",
            "glass shattering",
            "-o",
            str(out_path),
            "--preset",
            "tiny",
            "--seconds",
            "0.3",
            "--steps",
            "2",
            "--seed",
            "0",
        ]
    )
    assert code == 0
    assert out_path.exists()
    assert out_path.stat().st_size > 44  # bigger than a bare WAV header


def test_version_flag_exits_zero():
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
