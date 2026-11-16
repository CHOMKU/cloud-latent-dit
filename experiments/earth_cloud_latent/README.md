# Earth/cloud latent experiment

This project implements the proposed two-stage model: an India-wide reconstruction autoencoder, followed by a shared encoder with spatial Earth and cloud heads. A screened October 5 raw INSAT patch around Raipur supplies a weak reference for the Earth features at the same coordinates. The screenshot supplies geography only.

The model is an experiment in weakly supervised separation. A good reconstruction and two distinct codes do not prove that the codes contain pure Earth and pure cloud information. Cloud-zero images are inferred backgrounds, not measurements under opaque clouds.

The first full experiment is finished. See [findings and figures](EXPERIMENT_RESULTS.md): the model reconstructs the images, but the inferred background still contains cloud structure.

## Run

Use the existing Python environment with PyTorch/CUDA, NumPy, h5py, SciPy and Matplotlib. Commands run from this directory:

```powershell
python -m unittest discover -s tests -v
python prepare_data.py
python -u run_experiment.py --run experiment_v1
python evaluate_experiment.py --run experiment_v1
python verify_outputs.py --run experiment_v1
```

Preparation and training resume using the same command. Completed stages are reused only when their data/reference, frozen teacher, and configuration signatures match. New resumable checkpoints embed the selected weights so an interrupted best-file write can be repaired. An interrupted epoch restarts from the last saved epoch. To change a schedule, weights or data, use a new `--run` name. Raw files are never modified.

For a quick plumbing test, explicitly use a separate output:

```powershell
python run_experiment.py --run gpu_smoke --epochs 1 --smoke-steps 2 --seeds 42 --no-ablation
```

Smoke results are marked and do not establish model quality. Do not use `prepare_data.py --limit` against a full cache unless you intend to replace its active manifest with an explicitly limited dataset.

For a new INSAT-3DR scene on the same geographic product grid:

```powershell
python infer_scene.py --checkpoint runs/experiment_v1/seed_42/split/best.pt --source "D:/cloud/data/raw/3RIMG_L1C_ASIA_MER/3RIMG_L1C_ASIA_MER/2026/OCT/05OCT/3RIMG_05OCT2026_0415_L1C_ASIA_MER_V01R00.h5" --output runs/experiment_v1/october_india_latents.npz
```

Inference saves calibrated inputs and reconstructions, the two 64-channel latent maps, latent-grid latitude/longitude, valid support masks, a cloud-zero background estimate, and source/checkpoint provenance. Cloud reconstruction effects in Kelvin are learned output differences, not a physical additive decomposition of infrared radiation.

## Data and leakage controls

- Domain: 67–99 E and 5–38 N, native projected grid. Training samples 128 by 128 tiles throughout the domain.
- First experiment: INSAT-3DR, TIR1/TIR2. INSAT-3DS is inventoried but withheld pending cross-sensor calibration checks.
- Available 3DR input files: 2,987. Preparation accepted 2,875 and excluded 108 truncated files plus 4 with less than 80% valid domain coverage. Individual reasons are in `cache/manifest.json`.
- Train: 2,079 frames, July 1–August 29. Validation: 387 frames, August 30–September 8. Test: 409 frames, September 9–20. Missing calendar days remain missing. All samples from a day remain together.
- Normalization uses training frames only. Cache values are float16 calibrated Kelvin, with each file's maximum quantization error recorded (at most 0.126 K). Reference values retain float32 precision.
- The October patch is an explicit external prior. July–September results are retrospective representation experiments, not causal forecasting backtests.
- The reference is applied only to identical geographic crops. Encoder support masks account for the full receptive field, invalid pixels and padding. Both heads share a local convolutional encoder without spatial normalization or image skip connections.

## Training and outputs

Defaults in `config.json`: 6 autoencoder epochs, 8 split-model epochs, two spatial tiles per frame per epoch, batch size 16, seeds 42 and 137. Every training frame is visited twice per epoch. A seed-42 ablation removes the reference-alignment term while retaining the other losses and the clear-cloud neutral-code term.

The objective combines masked reconstruction, normalized structural reference alignment, clear-reference reconstruction with a neutral cloud code, bounded latent separation, and an Earth variance floor. Constant student features cannot evade reference matching. No unlimited distance-maximization term is used.

- `reference/`: extracted October candidates, selected support mask and verification.
- `cache/manifest.json`: source identities, calibration checks, partitions and normalization.
- `runs/experiment_v1/status.json`: overall run state.
- `runs/experiment_v1/seed_*/pretrain/`: plain autoencoder checkpoints and history.
- `runs/experiment_v1/seed_*/reference_latent.npz`: frozen clear-reference embeddings and provenance.
- `runs/experiment_v1/seed_*/split/`: two-head model checkpoints and histories.
- `runs/experiment_v1/seed_42/split_no_reference/`: reference-alignment ablation.
- `runs/experiment_v1/report/`: held-out metrics, India-wide latents, geographic imagery, temperature sensitivity, code swaps, synthetic cold-anomaly probe and `RESULTS.md`.

A future cloud-motion experiment can consume `cloud_latent` and `valid_latent_mask`; motion prediction is not implemented here. Independent cloud labels and clear references in other regions are needed before claiming physically correct separation across India.
