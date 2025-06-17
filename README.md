# foleydiff

**Latent-diffusion text-to-audio and sound-effect generation, in PyTorch.**

foleydiff implements a compact text → audio latent diffusion stack from scratch:
a mel-spectrogram VAE, a conditional 1-D U-Net denoiser, DDPM/DDIM samplers and a
Griffin-Lim vocoder. It depends only on PyTorch and NumPy and runs on CPU.

> The components ship with random weights — foleydiff is the machinery, not a
> pretrained model.

## Install

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e .
```

## Quick start

```python
from foleydiff import TextToAudioPipeline, save_wav
from foleydiff.presets import get_preset

pipe = TextToAudioPipeline(get_preset("tiny"))
audio = pipe.generate("rain on a tin roof", seconds=2.0, seed=0)
save_wav("rain.wav", audio, pipe.config.mel.sample_rate)
```

## License

MIT
