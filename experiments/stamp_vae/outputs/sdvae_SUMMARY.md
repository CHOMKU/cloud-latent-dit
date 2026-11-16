# Pretrained VAE fine-tuned on 3 satellite channels

Base model: `stabilityai/sd-vae-ft-mse` (RGB autoencoder). Packed **VIS, TIR1, TIR2** as the 3 channels.
Fine-tuned on **78** August stamps (flips/rotations). Too little data to train a VAE from scratch.

- VIS reconstruction MSE: **0.0004**
- Cloud-like latent channels: `[0, 2]`
- Earth-like latent channels: `[3, 1]`

Look at `reconstructions.png` (input vs decode) and `latent_channels.png` (one hidden map at a time).
Output: `D:\cloud\results\cloud_pretrained_vae_aug2026`
