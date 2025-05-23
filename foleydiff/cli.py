"""Command-line interface: ``foleydiff generate`` / ``foleydiff info``."""

from __future__ import annotations

import argparse
from typing import List, Optional

from .audio.io import save_wav
from .presets import get_preset, list_presets
from .samplers.base import available_samplers
from .schedules import available_schedules
from .utils import seed_everything
from .version import __version__


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="foleydiff",
        description="Latent-diffusion text-to-audio and sound-effect generation.",
    )
    parser.add_argument("--version", action="version", version=f"foleydiff {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate", help="synthesise audio from a text prompt")
    gen.add_argument("prompt", help="text description of the sound to generate")
    gen.add_argument("-o", "--output", default="out.wav", help="output WAV path")
    gen.add_argument(
        "--preset", default="tiny", choices=list_presets(), help="model preset"
    )
    gen.add_argument("--seconds", type=float, default=2.0, help="duration in seconds")
    gen.add_argument("--steps", type=int, default=None, help="number of sampler steps")
    gen.add_argument(
        "--sampler", default="ddim", choices=available_samplers(), help="sampler"
    )
    gen.add_argument("--eta", type=float, default=0.0, help="DDIM stochasticity (0-1)")
    gen.add_argument("--guidance", type=float, default=None, help="CFG scale")
    gen.add_argument("--seed", type=int, default=None, help="random seed")

    info = sub.add_parser("info", help="print configuration and model size")
    info.add_argument(
        "--preset", default="small", choices=list_presets(), help="model preset"
    )
    return parser


def _run_generate(args: argparse.Namespace) -> int:
    # Imported lazily so `foleydiff info`/`--version` stay fast and torch-free.
    from .pipeline import TextToAudioPipeline

    if args.seed is not None:
        seed_everything(args.seed)
    pipeline = TextToAudioPipeline(get_preset(args.preset))
    waveform = pipeline.generate(
        args.prompt,
        seconds=args.seconds,
        steps=args.steps,
        guidance_scale=args.guidance,
        sampler=args.sampler,
        eta=args.eta,
        seed=args.seed,
    )
    save_wav(args.output, waveform, pipeline.config.mel.sample_rate)
    print(
        f"wrote {waveform.shape[-1]} samples "
        f"({args.seconds:.1f}s @ {pipeline.config.mel.sample_rate} Hz) to {args.output}"
    )
    return 0


def _run_info(args: argparse.Namespace) -> int:
    config = get_preset(args.preset)
    print(f"foleydiff {__version__}")
    print(f"preset:        {args.preset}")
    print(f"sample rate:   {config.mel.sample_rate} Hz")
    print(f"mel bands:     {config.mel.n_mels}")
    print(f"latent ch:     {config.autoencoder.latent_channels}")
    print(f"prediction:    {config.diffusion.prediction_type}")
    print(f"beta schedule: {config.diffusion.beta_schedule}")
    print(f"samplers:      {', '.join(available_samplers())}")
    print(f"schedules:     {', '.join(available_schedules())}")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    """Entry point used by the ``foleydiff`` console script."""
    args = _build_parser().parse_args(argv)
    if args.command == "generate":
        return _run_generate(args)
    if args.command == "info":
        return _run_info(args)
    return 1  # pragma: no cover - argparse enforces a valid command


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
