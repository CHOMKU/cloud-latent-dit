# VAE: same image out, then split Earth vs cloud latents

Encoder compresses each satellite stamp to **16 hidden variables**.
Decoder should return the same image (see `reconstructions.png`).
Sweeping one variable at a time (`latent_dim_sweep.png`) shows which hidden numbers paint **cloud** vs **dark Earth**.

- Stamps trained: **78** August 3SIMG VIS+TIR crops
- Reconstruction VIS MSE: **0.0115** (on 0–1 albedo scale)
- Cloud-like dims: `[8, 5, 9, 2, 7]`
- Earth-like dims: `[14, 1, 6, 12, 10]`

| dim | ΔVIS (high-low) | ΔTIR | cloudish score |
|---:|---:|---:|---:|
| z8 | +0.103 | -0.210 | +0.313 |
| z5 | +0.015 | -0.035 | +0.051 |
| z9 | +0.024 | -0.017 | +0.041 |
| z2 | -0.006 | -0.034 | +0.028 |
| z7 | -0.004 | -0.031 | +0.027 |
| z3 | +0.018 | -0.007 | +0.025 |
| z11 | -0.002 | -0.026 | +0.023 |
| z13 | +0.006 | -0.002 | +0.007 |
| z0 | -0.035 | -0.030 | -0.005 |
| z4 | -0.014 | -0.002 | -0.012 |
| z15 | +0.010 | +0.023 | -0.013 |
| z14 | +0.017 | +0.037 | -0.020 |
| z1 | -0.010 | +0.012 | -0.022 |
| z6 | -0.021 | +0.037 | -0.058 |
| z12 | -0.036 | +0.038 | -0.074 |
| z10 | -0.245 | +0.327 | -0.573 |

Then: keep only Earth dims → decoder paints background; keep only cloud dims → decoder paints cloud.
Output: `D:\cloud\results\cloud_vae_latent_aug2026`
