# Architecture

foleydiff is a *latent* diffusion model: instead of denoising raw audio (or even
raw spectrograms), it denoises a compact latent sequence produced by an
autoencoder. This keeps the diffusion model small and the time axis short.

```
text prompt
    │
    ▼
HashingTextEncoder ─────────► context  (B, L, D)
                                   │ cross-attention
pure noise  (B, C, T')            │
    │                             ▼
    ├────────────►  UNet1D  ◄── timestep t
    │   (reverse diffusion loop, DDPM / DDIM)
    ▼
latent  (B, C, T')
    │  AudioAutoencoder.decode
    ▼
log-mel  (B, n_mels, T)
    │  exp
    ▼
mel power  (B, n_mels, T)
    │  GriffinLimVocoder  (mel⁻¹ + Griffin-Lim)
    ▼
waveform  (B, samples)
```

## Components

### Mel front end (`audio/mel.py`)
A standard STFT followed by a triangular mel filterbank. Defaults follow the
AudioLDM family: 16 kHz, `n_fft=1024`, `hop=256`, 64 mel bands. The filterbank is
exposed as a buffer so the vocoder can reuse its pseudo-inverse.

### Autoencoder (`models/autoencoder.py`)
A 1-D convolutional VAE that treats mel bands as channels and compresses only the
*time* axis (by `2^(levels-1)`). The encoder yields a diagonal-Gaussian posterior;
the decoder reconstructs log-mel frames. Working in this latent space is what
makes the diffusion model cheap.

### Diffusion process (`diffusion.py`)
Owns the schedule-derived constants (`alphas_cumprod`, …) and the algebra that
converts between the three things a denoiser can predict — noise (`epsilon`),
clean sample (`x0`) and velocity (`v`). Samplers call `to_x0_eps` and stay
agnostic to the parametrisation.

### Denoiser (`models/unet1d.py`)
A timestep- and text-conditioned 1-D U-Net. Residual blocks inject the timestep
embedding (FiLM-style); self-attention and cross-attention operate at the
configured resolutions. The up path realigns feature lengths with interpolation,
so latents of any length are accepted.

### Text conditioning (`conditioning/text.py`)
`HashingTextEncoder` hashes whitespace tokens into a learned embedding table and
contextualises them with a tiny transformer. No tokenizer download, no pretrained
weights — and it is fully swappable for a frozen T5 if you want one.

### Samplers (`samplers/`)
`DDPMSampler` walks the full schedule (slow, faithful). `DDIMSampler` subsamples
the schedule for fast inference and is deterministic at `eta=0`. Both support
classifier-free guidance.

### Vocoder (`audio/griffinlim.py`)
Griffin-Lim has no learned parameters, so the pipeline is self-contained and runs
end-to-end on CPU. Quality is modest; swap in a neural vocoder for production.

See [design-notes.md](design-notes.md) for the *why* behind these choices.
