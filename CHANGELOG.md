# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project adheres
to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.3.0] - 2026-06-28

### Added
- Classifier-free guidance support in both samplers via `guidance_scale`.
- `TextToAudioPipeline.encode_audio` and `slerp` for latent-space editing.
- `examples/` gallery and a `benchmarks/` sampler micro-benchmark.
- Sampler registry (`get_sampler`, `available_samplers`) for pluggable samplers.

### Changed
- `generate` now threads a single RNG generator through the sampler and the
  vocoder so a seed reproduces the whole waveform end to end.

## [0.2.0] - 2026-06-28

### Added
- DDIM sampler with deterministic (`eta=0`) and stochastic modes.
- `v_prediction` and `sample` parametrisations alongside `epsilon`.
- Griffin-Lim vocoder and mel pseudo-inverse for weight-free reconstruction.
- `tiny` / `small` configuration presets and the `foleydiff` CLI.

### Changed
- Mel front end defaults aligned with the AudioLDM family (16 kHz, 64 mels).

## [0.1.0] - 2026-06-28

### Added
- Initial public release: Gaussian diffusion process, 1-D conditional U-Net,
  mel-spectrogram VAE, hashing text encoder and the ancestral DDPM sampler.
- Project scaffolding: packaging, linting, typing, CI and test suite.

[Unreleased]: https://github.com/hazelp343/foleydiff/compare/v0.3.0...HEAD
[0.3.0]: https://github.com/hazelp343/foleydiff/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/hazelp343/foleydiff/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/hazelp343/foleydiff/releases/tag/v0.1.0
