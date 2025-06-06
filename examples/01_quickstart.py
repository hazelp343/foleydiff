"""Quickstart: generate a single sound effect from a text prompt.

    python examples/01_quickstart.py

Note: the bundled weights are randomly initialised, so the audio is noise-shaped
until you train the model. The point is to show the end-to-end call.
"""

from foleydiff import TextToAudioPipeline, save_wav
from foleydiff.presets import get_preset


def main() -> None:
    pipe = TextToAudioPipeline(get_preset("tiny"))
    audio = pipe.generate(
        "rain on a tin roof",
        seconds=2.0,
        steps=40,
        sampler="ddim",
        seed=0,
    )
    save_wav("quickstart.wav", audio, pipe.config.mel.sample_rate)
    print(f"wrote quickstart.wav ({audio.shape[-1]} samples)")


if __name__ == "__main__":
    main()
