# Training

foleydiff ships the *components* of a latent audio diffusion model with random
weights and the building blocks to train them, but it deliberately does **not**
bundle a full trainer or a dataset loader — those choices belong to your project.
This page sketches how the pieces fit together so you can wire up your own loop.

## The two things to train

1. **The autoencoder** (`AudioAutoencoder`) — learns the mel ↔ latent mapping.
   Train it first (or jointly) with a reconstruction + KL objective:

   ```python
   recon, posterior = autoencoder(log_mel)
   loss = F.l1_loss(recon, log_mel) + beta * posterior.kl()
   ```

2. **The denoiser** (`UNet1D`) — learns to generate latents. Freeze the
   autoencoder, encode audio to latents, and minimise the diffusion loss:

   ```python
   from foleydiff import GaussianDiffusion

   diffusion = GaussianDiffusion(config.diffusion)
   latent = autoencoder.encode(log_mel).sample()
   context = text_encoder.encode(prompts)
   t = torch.randint(0, diffusion.num_timesteps, (latent.shape[0],))
   loss = diffusion.loss(unet, latent, t, context=context)
   loss.backward()
   ```

`GaussianDiffusion.loss` handles `q_sample`, the chosen parametrisation target
(`epsilon` / `v_prediction` / `sample`) and the MSE for you.

## A minimal loop

```python
opt = torch.optim.AdamW(unet.parameters(), lr=1e-4)
for log_mel, prompts in loader:
    latent = autoencoder.encode(log_mel).sample().detach()
    context = text_encoder.encode(prompts)
    t = torch.randint(0, diffusion.num_timesteps, (latent.shape[0],))
    loss = diffusion.loss(unet, latent, t, context=context)
    opt.zero_grad(); loss.backward(); opt.step()
```

## Classifier-free guidance

To use guidance at inference, train the denoiser to also model the
*unconditional* distribution: drop the prompt (encode `""`) for ~10% of batches.
At sampling time pass `guidance_scale > 1`.

## Tips

- Start with the `tiny` preset to validate your loop end to end in seconds.
- Normalise latents (set `AutoencoderConfig.scale_factor`) so their variance is
  roughly 1 before diffusion — this stabilises training, exactly as in image LDM.
- See [design-notes.md](design-notes.md) for the reasoning behind the defaults.
