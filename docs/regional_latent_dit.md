# Regional cloud VAE and five-hour latent diffusion transformer

This package learns from regional INSAT thermal imagery and produces **20 joint 15-minute predictions (five hours)** for the Patnagarh site. It predicts TIR1, TIR2 and WV brightness temperatures in Kelvin. It does not predict plant power or retrieve humidity. WV, geographic position, local solar time, season, and available cloud motion supply atmospheric context.

## Architecture and data controls

- Regional patches move across the full available satellite footprint. Eight available history frames cover up to four hours. A 320-pixel local context and aspect-preserving coarse full-footprint imagery condition a central 128-pixel forecast; the final site product is 64 pixels.
- A local convolutional VAE compresses each frame by four in each spatial direction to eight latent channels. Its encoder receptive field is 21 pixels; invalid observations exclude every overlapping latent from target losses.
- A geography/time-only surface prior and a past-only warm TIR reference provide an uncertain static component. Persistent cold cover lowers reference confidence. WV remains dynamic. A separate contrastive head uses confident, same-sensor flow-aligned pairs; forecasting latents are not forced to remain constant in time.
- The DiT uses width 192, eight blocks and six heads, shifted spatial windows, temporal attention across 20 leads, and cross-attention to past local and regional context. Motion conditions the complete generated future; it does not impose an advective residual limit.
- Cosine v-prediction uses `v = alpha * noise - sigma * clean`; inference uses 30-step deterministic DDIM and independently seeded joint ensemble trajectories.
- Every HDF5 file uses its own thermal lookup tables. Missing data are masks, not clear sky. History availability is scan end plus five minutes; issue times use quarter-hour plus 13m30s. The last output midpoint is exactly issue plus 300 minutes.
- Training: available 2024/2025 dates and June–August 2026. Validation: September 1–7. Historical comparison: September 8–20. Later-day payloads stay locked until a receipt binds model, archive, calibration, ensemble settings and metric definitions.

## Commands

Set `raw_root`, `run_root`, and `cache_root` in `configs/regional_latent_dit.json`. From the repository root:

```bash
python -m unittest discover -s tests/latent_dit -p 'test_*.py' -v
python -m cloud_latent_dit index --run-id regional
python -m cloud_latent_dit pilot --run-id pilot --vae-updates 20 --dit-updates 20
python -m cloud_latent_dit train-vae --run-id regional_training --case-count 1024 --validation-count 64
python -m cloud_latent_dit check-vae --run-id regional_training --checkpoint runs/latent_dit/regional_training/vae_best.pt
python -m cloud_latent_dit train-dit --run-id regional_training --vae-checkpoint runs/latent_dit/regional_training/vae_frozen.pt
```

`vae_frozen.pt` is created only after the representation passes its validation gate: every channel MAE ≤ 1 K and at least 90% retention of cold objects with area ≥ 4 pixels at IoU ≥ 0.5. No eligible objects is unassessed. Failure requires representation improvement; it is not permission to train a lossy forecasting model.

Use `--resume .../vae_last.pt` or `--resume .../dit_last.pt` to continue an interrupted run. `--max-updates` is a total optimizer-update limit, not additional updates. Contracts bind normalization, archive, case subsets and architecture; incompatible resumes fail explicitly. Checkpoints include optimizer/scaler and Python/NumPy/PyTorch RNG state. Use a new run ID when changing case/config contracts.

After a passing representation and a selected DiT checkpoint:

```bash
python -m cloud_latent_dit evaluate --run-id validation_eval --partition validation --case-count 64 --members 16 --checkpoint runs/latent_dit/regional_training/dit_best.pt
python -m cloud_latent_dit freeze-evaluation --run-id frozen_eval --members 16 --checkpoint runs/latent_dit/regional_training/dit_best.pt
python -m cloud_latent_dit evaluate --run-id historical_eval --partition historical --case-count 64 --members 16 --checkpoint runs/latent_dit/regional_training/dit_best.pt --freeze-receipt runs/latent_dit/frozen_eval/evaluation_receipt.json
python -m cloud_latent_dit predict --run-id site_forecast --issue 2026-09-14T06:13:30+00:00 --members 16 --checkpoint runs/latent_dit/regional_training/dit_best.pt
```

The predictor never attaches actual future observations. It exports the ensemble mean and spread using the original HDF5/NPZ format and preserves seeds, input IDs and individual ensemble members separately.

Evaluation streams cases, keeps all metrics, and retains at most five predeclared full ensembles within the quota. Field MAE/RMSE/CRPS counts do not depend on advection confidence. Reports include Brier/reliability, cold-area CSI/FSS, object centroid/area/temperature errors, and new-cold-area events relative to confident advection. Event calibration uses validation only.

`compare` declares the regional, site-only, no-flow-conditioning, and no-background/contrastive comparison matrix. Scientific comparisons remain unmeasured until those runs and their evaluations complete.

The sequential research runner is:

```bash
python -m cloud_latent_dit research --run-id regional_training --case-count 1024 --validation-count 64
```

The process writes `status.json`, `status_vae.json`, `status_dit.json` and resumable checkpoints. A failed VAE gate stops at `representation_improvement_required`. Use `--regional-only` to omit matched-budget comparison training.

On Windows scientific environments, import pandas before unittest discovery:

```bash
python -c "import pandas; import unittest; r=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover('tests')); raise SystemExit(not r.wasSuccessful())"
```
