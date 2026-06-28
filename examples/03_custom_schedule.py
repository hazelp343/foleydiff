"""Assemble a pipeline with a custom diffusion configuration.

Swaps the default scaled-linear / epsilon setup for a cosine schedule with
v-prediction, which often behaves better at the noisy end of the trajectory.

    python examples/03_custom_schedule.py
"""

from foleydiff import TextToAudioPipeline, save_wav
from foleydiff.config import (
    AutoencoderConfig,
    DiffusionConfig,
    MelConfig,
    PipelineConfig,
    TextEncoderConfig,
    UNetConfig,
)


def build_config() -> PipelineConfig:
    return PipelineConfig(
        mel=MelConfig(n_fft=256, hop_length=64, n_mels=32),
        autoencoder=AutoencoderConfig(
            n_mels=32, hidden_channels=16, latent_channels=4, channel_multipliers=(1, 2)
        ),
        unet=UNetConfig(
            in_channels=4, base_channels=16, channel_multipliers=(1, 2), context_dim=32
        ),
        text_encoder=TextEncoderConfig(vocab_size=1024, embed_dim=32, n_layers=1),
        diffusion=DiffusionConfig(
            num_train_timesteps=400,
            beta_schedule="cosine",
            prediction_type="v_prediction",
        ),
        default_steps=25,
    )


def main() -> None:
    pipe = TextToAudioPipeline(build_config())
    audio = pipe.generate("electric hum", seconds=1.5, seed=3)
    save_wav("custom_schedule.wav", audio, pipe.config.mel.sample_rate)
    print(f"prediction type: {pipe.config.diffusion.prediction_type}")
    print(f"schedule:        {pipe.config.diffusion.beta_schedule}")


if __name__ == "__main__":
    main()
