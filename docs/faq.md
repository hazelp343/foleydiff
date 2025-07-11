# FAQ

### The generated audio is just noise — is it broken?

No. foleydiff ships with **randomly initialised** weights; it is a framework, not
a pretrained model. Train the autoencoder and denoiser (see
[training.md](training.md)) or load your own checkpoint to get meaningful audio.
The mel round-trip example (`examples/04_mel_roundtrip.py`) produces real audio
because it bypasses the diffusion model.

### Why Griffin-Lim instead of a neural vocoder?

So the package stays self-contained: no weights to download, no extra
dependencies, runs on CPU. Griffin-Lim is lossy on phase; swap in a neural
vocoder by implementing the same `mel -> waveform` interface for production
quality. See [design-notes.md](design-notes.md).

### Do I need a GPU?

No. Everything runs on CPU, and the `tiny` preset is sized for it. A GPU only
helps when training at scale — move the pipeline with `pipeline.to("cuda")`.

### How do I make generation reproducible?

Pass `seed=` to `generate`. A single RNG drives both the sampler and the
vocoder's phase initialisation, so the whole waveform is reproducible.

### Can I use a real text encoder like T5?

Yes. The pipeline only needs something that maps prompts to
`(batch, length, context_dim)` embeddings. Replace `HashingTextEncoder` and set
`UNetConfig.context_dim` to match the encoder's hidden size.

### DDIM vs DDPM — which should I use?

DDIM for fast, deterministic inference (tens of steps). DDPM walks the full
training schedule — slower but the faithful reference. Both support guidance.

### What sample rate / mel settings does it use?

Defaults follow the AudioLDM family: 16 kHz, `n_fft=1024`, `hop=256`, 64 mel
bands. All are configurable via `MelConfig`.
