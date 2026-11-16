# Earth/cloud representation experiment

The configured training run is complete. These are weakly supervised representations, not independently validated physical cloud/surface retrievals.

Protocol: Retrospective July–September reconstruction/separation with an October clear-sky prior

Excluded source files: 112. Partition counts: {'train': 2079, 'validation': 387, 'test': 409}.

| Model | Selected epoch | TIR1 test MAE (K) | TIR2 test MAE (K) | Reference structural MSE |
|---|---:|---:|---:|---:|
| seed_42/pretrain | 6 | 1.840 | 1.842 | 1.8921 |
| seed_42/split | 8 | 1.800 | 1.865 | 1.7146 |
| seed_42/split_no_reference | 8 | 1.326 | 1.349 | 1.9186 |
| seed_137/pretrain | 6 | 1.887 | 1.884 | 1.8797 |
| seed_137/split | 7 | 1.888 | 1.786 | 1.7824 |

Test reconstruction uses one fixed spatial tile per held-out frame; all held-out frames participate. This measures reconstruction, not cloud removal accuracy. Full-scene inference is shown separately.

All-domain training coverage: 100.0% of 32-pixel cells received at least one training tile.

[India-wide decomposition](india_decomposition.jpg) · [Clear-reference diagnostic](clear_reference_decomposition.jpg) · [Code swap](code_swap.jpg) · [Synthetic probe](synthetic_probe.jpg) · [Training coverage](training_coverage.jpg)

These figures sit in this `outputs/` folder.

## Controlled cold-anomaly probe

A different October morning frame is used as a heuristic clear target. An ellipse is cooled by 30 K. This is a synthetic perturbation, not a physical cloud simulation or proof of performance on real clouds.

```json
{
  "status": "diagnostic_only",
  "target_time_utc": "2026-10-05T03:45:00+00:00",
  "training_reference_time_utc": "2026-10-05T04:15:00+00:00",
  "target_label": "Different morning frame, screened with warm-TIR and low-VIS heuristics; not independent ground truth",
  "perturbation": "30 K elliptical cold anomaly, not a radiative-transfer cloud simulation",
  "occluded_pixels": 1264,
  "corrupted_input_mae_K": [
    30.0,
    30.0
  ],
  "model_background_mae_K": [
    24.581884384155273,
    25.122703552246094
  ],
  "fixed_reference_template_mae_K": [
    0.8199385404586792,
    0.6500439047813416
  ],
  "reconstruction_mae_K": [
    28.2468318939209,
    28.852697372436523
  ]
}
```

## Limitations

- No independent real-cloud masks or true surface observations beneath opaque clouds
- No labelled spatial-leakage classifier: geographic identity in cloud codes remains unvalidated
- No causal historical forecasting claim with this future October reference

The October prior is later than the July–September imagery. These results cannot be reported as a leakage-free historical forecasting backtest.

Full metrics, including masked per-channel variation, collapsed-channel counts, same-location temporal changes, temperature sensitivity, cloud-code removal effects, and selected epochs, are in [metrics.json](metrics.json). The numerical representations and geography are in `india_latents.npz` and `clear_reference_latents.npz`.
