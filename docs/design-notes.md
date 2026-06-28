# Design notes

Some of the non-obvious decisions and the reasoning behind them.

## Why latent diffusion (not waveform or raw-spectrogram)?

Diffusing 4 seconds of 16 kHz audio directly means a 64k-long sequence; even a
mel-spectrogram is `64 × ~250`. By compressing the time axis through a VAE first,
the U-Net denoises a much shorter latent. This is the same trick that made image
latent diffusion practical, applied to the (single) time axis here.

## Why a 1-D U-Net over a 2-D one?

The autoencoder collapses the frequency axis into channels, so the latent is a
*sequence* `(B, C, T')`, not an image. A 1-D U-Net matches that shape and has far
fewer parameters than a 2-D model with comparable receptive field. The trade-off
is that frequency structure is modelled entirely by the autoencoder, not the
diffusion model — acceptable for a compact, educational library.

## Prediction parametrisation

All three of `epsilon`, `v_prediction` and `sample` are supported. `epsilon` is
the well-trodden default; `v_prediction` tends to converge faster and behaves
better at the noisy end of the schedule. The key design choice is that the
*sampler* never branches on this: `GaussianDiffusion.to_x0_eps` converts any raw
model output into `(x0, eps)`, which is all DDPM/DDIM need.

## Griffin-Lim as the default vocoder

A neural vocoder (HiFi-GAN, BigVGAN, DAC) sounds far better, but it needs
weights, which means a download and a heavier dependency. Griffin-Lim is
parameter-free, so `pip install foleydiff` gives you a pipeline that runs
end-to-end on CPU with nothing else. The vocoder is a clean seam: implement the
same `mel -> waveform` call and drop in something better.

## The hashing text encoder

Pulling in `transformers` + a T5 checkpoint would dominate install size and
runtime for what is meant to be a small library. Hashing tokens into a learned
embedding table gives a dependency-free, deterministic conditioner that is good
enough to demonstrate cross-attention conditioning and trains end-to-end. Anything
returning `(B, L, context_dim)` embeddings can replace it.

## Length robustness

Real prompts map to arbitrary durations, so latents are not guaranteed to have
power-of-two lengths. The U-Net's up path therefore realigns each feature map to
its skip connection with `F.interpolate` rather than assuming exact halving. The
autoencoder reflects/pads the time axis to a multiple of its downscale factor and
crops back on decode.

## Reproducibility

A single `torch.Generator` is threaded through both the sampler and the vocoder's
random phase init. Without this, two `generate(seed=...)` calls would diverge at
the Griffin-Lim stage because it draws from the global RNG.

## Known limitations / TODOs

- Griffin-Lim phase artifacts; a neural-vocoder adapter is the obvious next step.
- No training loop ships in the package — `GaussianDiffusion.loss` is the hook,
  but the trainer lives outside the library for now.
- Inpainting / editing is only partially exposed (`encode_audio`, `slerp`).
