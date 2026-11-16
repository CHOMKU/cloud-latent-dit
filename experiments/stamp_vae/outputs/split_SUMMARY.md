# VAE latent split: Earth cells vs cloud cells

Pretrained VAE encodes the stamp. A hyperplane in the **4-D latent** marks each 32×32 cell as Earth or cloud.
Decoder of Earth cells → background. Decoder of cloud cells → cloud. Residual = input − Earth decode.

- SVM vs GMM labels: **94.7%**
- Cloud cells overall: **40.3%**

| Stamp | Recon MSE | Cloud cell frac | Residual mean |
|---|---:|---:|---:|
| 3SIMG_05AUG2026_0400_L1C_ASIA_MER_V01R00 | 0.0004 | 0.43 | 0.006 |
| 3SIMG_05AUG2026_0600_L1C_ASIA_MER_V01R00 | 0.0010 | 0.52 | 0.025 |
| 3SIMG_18AUG2026_0800_L1C_ASIA_MER_V01R00 | 0.0002 | 0.97 | 0.167 |
| 3SIMG_31AUG2026_0400_L1C_ASIA_MER_V01R00 | 0.0002 | 0.63 | 0.057 |
| 3SIMG_31AUG2026_0600_L1C_ASIA_MER_V01R00 | 0.0003 | 0.60 | 0.130 |
| 3SIMG_18AUG2026_0600_L1C_ASIA_MER_V01R00 | 0.0002 | 0.92 | 0.250 |

Output: `D:\cloud\results\cloud_vae_latent_split_aug2026`
