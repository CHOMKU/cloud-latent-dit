# Earlier VAE and diffusion versions

These runs came **before** the main CloudVAE + CloudDiT package. They are included so the GitHub page shows the full search, including versions that did **not** beat the regional latent DiT.

None of these is the resume headline. The headline remains the 5-hour CloudDiT in the repository root.

Checkpoints and satellite archives stay off GitHub. This folder has code, metrics, and example figures.

| Experiment | What it is | Why it lost |
|---|---|---|
| [Motion VAE v1 / v2 / VQ-VAE](motion_vae/) | Flow-identity compressors on the same 128×128 Kelvin patches | Better motion identity, worse cold-cloud reconstruction than CloudVAE (`vae_best.pt` ~2 K TIR1 vs 4.7–16 K cold MAE here) |
| [Stamp ConvVAE + SD-VAE](stamp_vae/) | 16-D ConvVAE and a fine-tuned Stable Diffusion VAE on 78 August VIS+TIR stamps | Tiny dataset, RGB-style autoencoder, no 5-hour forecast |
| [Earth/cloud two-head VAE](earth_cloud_latent/) | India-wide TIR autoencoder with Earth and cloud heads | Reconstructs (~1.3–1.9 K MAE) but inferred background still holds cloud; synthetic 30 K hole recovery failed (24–25 K leftover) |
| [Pixel DDPM residual](diffusion_residual/) | 2-hour cloud-index diffusion on a SimVP mean | Ensemble mean no sharper than the deterministic backbone; 0 formation events in the 120-window sample |

---

## Motion VAE (same regional pipeline)

Trained on the frozen 1024-case INSAT TIR1/TIR2/WV patches. Goal: latent of a flow-warped earlier cloud stays near the current latent.

| Checkpoint | Updates | Flow-aligned dist | Scrambled dist | Cold-pixel MAE (K) |
|---|---:|---:|---:|---:|
| CloudVAE `vae_best` (kept) | 13,500 | ~0.99 | ~0.81 | ~2.0 TIR1 whole-image |
| Motion v1 | 400 | 0.19 | 0.755 | 8.05 |
| Motion v1 best | 11,400 of 15,000 | 0.12 | 0.90 | 3.29 |
| Motion v2 band-group | 1,400 | 0.14 | 0.834 | 4.74 |
| Motion VQ-VAE | 400 | 0.16 | 0.24 | 16.48 |

v1 learned motion identity (aligned << scrambled). It still smeared cold cores relative to CloudVAE. VQ-VAE collapsed. No new DiT was trained on these encoders.

![Motion VAE v1 reconstruction](motion_vae/outputs/motion_vae_u15000_reconstruction.png)

![Motion VAE v2 reconstruction](motion_vae/outputs/motion_vae_v2_u1400_reconstruction.png)

---

## Stamp ConvVAE and pretrained SD-VAE

August 2026 Kantabanji VIS+TIR stamps (78 frames). ConvVAE latent-16 reconstruction VIS MSE 0.0115. Fine-tuned `stabilityai/sd-vae-ft-mse` VIS MSE 0.0004 on too little data to be a nowcast model.

![ConvVAE reconstructions](stamp_vae/outputs/convvae_reconstructions.png)

---

## Earth / cloud two-head VAE

India domain (67–99 E, 5–38 N), INSAT-3DR TIR1/TIR2, two spatial 64-channel heads plus an October clear-patch prior. Test reconstruction ~1.3–1.9 K. Setting the cloud code to zero did **not** recover a 30 K synthetic cold hole (24.6 / 25.1 K leftover).

Full write-up: [earth_cloud_latent/EXPERIMENT_RESULTS.md](earth_cloud_latent/EXPERIMENT_RESULTS.md)

![India decomposition](earth_cloud_latent/outputs/india_decomposition.jpg)

---

## Pixel-space residual diffusion

`diffusion_nowcast.py`: conditional DDPM on `r = truth − SimVP` for 8 leads (2 hours), Kantabanji 128×128 cloud index. Sample of 120 windows, 8 members: ensemble-mean MAE tracks the deterministic backbone; formation detection 0/0.

![Diffusion ensemble demo](diffusion_residual/outputs/inference_demo.png)
