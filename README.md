# Cloud Latent DiT

**Regional 5-hour INSAT cloud nowcasting** with a conditional VAE and a spatiotemporal latent diffusion transformer.

Author: [Shubham Pratap](https://github.com/CHOMKU) · IIT Delhi · Applied Scientist track  
Supervisor: **Prof. Amit Mehndiratta**, Joint Professor, IIT Delhi and AIIMS New Delhi  
Site: Patnagarh, Odisha (20.712°N, 83.227°E)  
Horizon: **20 leads × 15 min = 5 hours** of TIR1 / TIR2 / water-vapour brightness temperature (Kelvin)

This repository is the research package behind a full regional training loop: archive indexing, masked reconstruction, optical-flow contrastive identity, v-prediction diffusion, DDIM sampling, and site-product export. Full satellite HDF5 archives are **not** included. Selected **CloudVAE checkpoints** live under [`checkpoints/`](checkpoints/) via Git LFS (see that folder’s README for true-val MAE / recall).

---

## Why this exists

Short-term solar operations need the next few hours of cloud structure, not only a site-crop advection. This system learns from the full INSAT ASIA MER thermal footprint, compresses each frame to a latent, and jointly generates the next 20 frames.

| Stage | Model | Role |
|---|---|---|
| Representation | **CloudVAE** (~299k params) | 3×128×128 K → 8×32×32 latent, decode back to Kelvin |
| Forecast | **CloudDiT** (~7.09M params) | Joint 20-lead cosine **v-prediction** in latent space, 30-step DDIM |
| Product | Site export | 64×64 Patnagarh crop, 16-member ensemble mean + spread |

Inputs are INSAT-3D / INSAT-3DS L1C ASIA MER channels **TIR1, TIR2, WV**, calibrated with each file's own LUT. The model does **not** emit GHI or plant MW; those are a later mapping.

---

## Architecture

```
INSAT HDF5 ──LUT──► Kelvin + valid mask
                     │
                     ├─ warm TIR background (30-day, same-sensor, ~90th percentile)
                     ├─ Farneback optical flow (same-sensor, cycle-checked)
                     └─ geography / local solar time / season / view geometry
                     │
              CloudVAE encode  3×128×128 → 8×32×32
                     │
              CloudDiT  (width 192, depth 8, heads 6, patch 2)
                     │  windowed spatial attn + temporal attn across 20 leads
                     │  + cross-attn to past local/regional context
                     │  + causal anchor (flow + last latent + physics prior)
                     │
              CloudVAE decode  8×32×32 → 3×128×128 Kelvin
                     │
              64×64 site crop, 16-member ensemble
```

Each DiT block uses AdaLN time modulation, shifted-window spatial attention, lead-biased temporal attention, and cross-attention to past context. A **CausalAnchorNet** builds a strictly causal 32×32 latent anchor from the last observed code, flow-advected code, and a physical prior. Training target is cosine continuous-time **v**, `v = α·noise − σ·clean`.

Representation loss is observation-masked (never a predicted cloud mask): scaled L1 + edge term + weighted posterior KL + optional flow-contrastive pull on confident same-cloud pairs.

---

## Measured results

### CloudVAE reconstruction (held-out validation case)

Coldest TIR1 179.9 K, checkpoint update 13,500. Broad cold clouds are retained; fine edges are smoothed.

![CloudVAE reconstruction](assets/decoder_example.png)

| Channel | MAE (K) |
|---|---|
| TIR1 | 1.96 |
| TIR2 | 1.80 |
| WV | 0.60 |

Regional VAE gate (all-channel MAE ≤ 1 K and ≥ 90% retention of TIR1 < 245 K objects) was **not** passed on the full run (best MAE ≈ 1.13 / 1.05 / 0.34 K, cold-object recall ≈ 0.64). DiT training below used a waived-gate encoder with fitted latent statistics so the diffusion loop could be measured.

### CloudDiT 5-hour forecasts (4-member mean vs later INSAT)

Issue clock 06:13 UTC, 30,000 optimizer updates, leads +60 / +180 / +300 min.

| Day | TIR1 MAE +1 h | +3 h | +5 h |
|---|---:|---:|---:|
| 2026-09-02 | 7.6 K | 10.2 K | 12.3 K |
| 2026-09-04 | 4.1 K | 7.6 K | 11.7 K |
| 2026-09-06 | 5.9 K | 14.3 K | 20.9 K |

![Forecast vs later satellite, 2 Sep 2026](assets/forecast_2026-09-02.png)

New deep convection remains the hard case: on 6 Sep the true field grew a cold cell while the ensemble mean stayed a smooth warm field (cold-pixel MAE 45–57 K). That is a real limitation of the current encoder + mean-of-members display, not a hidden metric.

Full per-lead JSON: [`assets/forecast_summary.json`](assets/forecast_summary.json). Additional panels: [`assets/forecast_2026-09-04.png`](assets/forecast_2026-09-04.png), [`assets/forecast_2026-09-06.png`](assets/forecast_2026-09-06.png).

---

## Training contract

- **History:** 8 frames over up to 4 hours, issue = scan end + 5 min, clock = quarter-hour + 13m30s.
- **Patch:** 320 px context → 128 px VAE target → 64 px site product.
- **Sampler:** regional (moving crops across the ASIA MER footprint), 1024 frozen train cases / 64 validation.
- **Splits:** train 2024–2025 + Jun–Aug 2026; val 1–7 Sep 2026; historical 8–20 Sep; later 5 Oct locked until an evaluation receipt.
- **Optim:** VAE AdamW 3e-4, 20k update cap; DiT AdamW 1e-4, 30k update cap, microbatch 1 × accum 8 (one update = 8 examples). Validation every 500 updates. EMA on DiT.
- **Hardware used:** NVIDIA RTX 2000 Ada (8 GB). Compact DiT was chosen so the laptop GPU could finish a 30k-update run.

---

## Repository layout

```
cloud_latent_dit/     package (CLI: python -m cloud_latent_dit)
  vae.py              CloudVAE encode/decode
  dit.py              CloudDiT + CausalAnchorNet
  train_vae.py        representation training + reconstruction gate
  train_dit.py        latent diffusion training
  research.py         stages A–J (VAE → gate → DiT → eval → site export)
  motion.py           same-sensor Farneback flow for contrastive identity
  background.py       warm clear-surface TIR reference
  predict.py / export.py   5-hour ensemble forecast product
tests/latent_dit/     unit + integration tests (no full archive required)
configs/              regional_latent_dit.json
docs/                 architecture and command notes
assets/               reconstruction and forecast figures
experiments/          earlier VAE / diffusion versions that did not beat this package
```

---

## Quick start

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -r requirements.txt     # torch with CUDA from pytorch.org if you train
python -m unittest discover -s tests/latent_dit -p "test_*.py" -v
```

On Windows, import `pandas` then `torch` before unittest discovery if you run the combined suite.

Set paths in `configs/regional_latent_dit.json` (`raw_root`, `run_root`, `cache_root`) to your INSAT L1C HDF5 tree.

```bash
python -m cloud_latent_dit index --run-id regional
python -m cloud_latent_dit research --run-id regional_training --case-count 1024 --validation-count 64
python -m cloud_latent_dit predict --run-id site_forecast \
  --issue 2026-09-14T06:13:30+00:00 --members 16 \
  --checkpoint runs/latent_dit/regional_training/dit_best.pt
```

`research` stops at `representation_improvement_required` if the VAE gate fails. `train-dit` requires `--vae-checkpoint`. See [docs/regional_latent_dit.md](docs/regional_latent_dit.md) for the full command list, gate definition, and evaluation protocol.

---

## Status

This is a measured research prototype, not an operational GHI product.

- Pipeline, contracts, resume, and tests are in this repo.
- Reconstruction of existing cold clouds is useful; **initiation of new cold cells at +3–5 h is not solved**.
- Checkpoints (~3.5 MB VAE, ~115–180 MB DiT) and the ~450 GB MOSDAC archive stay local.

---

## Earlier VAE and diffusion versions

Other compressors and a pixel-space DDPM were trained on the same INSAT archive. They are in [`experiments/`](experiments/) with code and figures. **None of them beat this CloudVAE + CloudDiT package** on cold-cloud reconstruction or 5-hour forecast structure.

| Version | Result vs this repo |
|---|---|
| Motion VAE v1 / v2 / VQ-VAE | Flow identity improved; cold-pixel MAE 3.3–16 K vs CloudVAE ~2 K TIR1 |
| Stamp ConvVAE / SD-VAE (78 August frames) | Reconstructs stamps; no regional 5-hour model |
| Earth/cloud two-head VAE | Reconstructs India TIR; inferred background still contains cloud |
| Pixel DDPM residual (2 h) | Ensemble mean matches the SimVP backbone; no new-cloud formation skill |

---

## Cite / contact

Shubham Pratap · [github.com/CHOMKU](https://github.com/CHOMKU) · pratapshubham815@gmail.com

If you use this code, please link this repository.
