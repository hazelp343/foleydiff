"""Batch-generate a small palette of sound effects in one pass.

python examples/02_sound_effects.py
"""

from foleydiff import TextToAudioPipeline, save_wav
from foleydiff.presets import get_preset

PROMPTS = [
    "a heavy wooden door creaking open",
    "footsteps on gravel",
    "a single thunderclap",
    "wind blowing through dry leaves",
]


def main() -> None:
    pipe = TextToAudioPipeline(get_preset("tiny"))
    # guidance_scale > 1 enables classifier-free guidance toward each prompt.
    batch = pipe.generate(PROMPTS, seconds=1.5, steps=40, guidance_scale=3.0, seed=7)
    for prompt, audio in zip(PROMPTS, batch):
        name = prompt.split(" ")[0] + ".wav"
        save_wav(name, audio, pipe.config.mel.sample_rate)
        print(f"{prompt!r} -> {name}")


if __name__ == "__main__":
    main()
