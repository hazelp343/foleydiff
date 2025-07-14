"""Micro-benchmark: sampler wall-clock vs. step count.

Not a quality benchmark -- it just times the reverse process for the `tiny`
preset so you can see how DDIM step count trades off against latency, and how
DDPM (full schedule) compares.

    python benchmarks/bench_sampler.py
"""

import time

import torch

from foleydiff import TextToAudioPipeline
from foleydiff.presets import get_preset


def _time(fn, repeats: int = 3) -> float:
    # one warm-up to discount lazy initialisation
    fn()
    best = float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - start)
    return best


def main() -> None:
    torch.manual_seed(0)
    pipe = TextToAudioPipeline(get_preset("tiny"))
    prompt = "a short metallic clang"

    print(f"{'sampler':<14}{'steps':>6}{'seconds/gen':>14}")
    print("-" * 34)
    for steps in (10, 25, 50):
        dt = _time(
            lambda s=steps: pipe.generate(prompt, seconds=1.0, steps=s, sampler="ddim")
        )
        print(f"{'ddim':<14}{steps:>6}{dt:>14.4f}")

    dt = _time(lambda: pipe.generate(prompt, seconds=1.0, sampler="ddpm"))
    n = pipe.config.diffusion.num_train_timesteps
    print(f"{'ddpm':<14}{n:>6}{dt:>14.4f}")


if __name__ == "__main__":
    main()
