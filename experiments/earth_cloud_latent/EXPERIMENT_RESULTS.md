# First implementation and experiment

The requested two-stage architecture is implemented and trained. This first run does **not yet achieve clean Earth/cloud separation**. Reconstruction works, and the clear-patch reference affects the Earth embedding, but cloud structure remains in the inferred background.

The reference comes from calibrated raw INSAT-3DR data on **5 October 2026 at nominal 04:15 UTC / 09:45 IST**, restricted to the geographic interior of the marked Raipur box. The screenshot was used only to locate the area. The native crop is 71 by 117 pixels; the heuristic clear support contains 7,386 pixels. Thin cirrus and warm low clouds have not been independently ruled out.

![Reference area in actual raw satellite imagery](reference/raw_india_region.jpg)

Training sampled tiles across the India domain (67–99 E, 5–38 N). Of 2,987 available July–September 3DR files, 2,875 passed preparation: 2,079 training, 387 validation, and 409 test frames. The 112 exclusions comprise 108 truncated files and 4 with insufficient valid coverage. All accepted projection metadata matched the reference. INSAT-3DS was inventoried separately and was not mixed into training.

Two seeds each completed six autoencoder epochs and eight split-model epochs. A third split run used seed 42 with reference alignment disabled. Every training frame supplied two spatial tiles per epoch. All 32-pixel domain cells received training coverage. Validation selected the checkpoints before the final test evaluation.

| Model | TIR1 test reconstruction MAE | TIR2 test reconstruction MAE | Reference structural MSE |
|---|---:|---:|---:|
| Seed 42: plain autoencoder | 1.840 K | 1.842 K | 1.8921 |
| Seed 42: Earth/cloud split | 1.800 K | 1.865 K | 1.7146 |
| Seed 42: alignment disabled | 1.326 K | 1.349 K | 1.9186 |
| Seed 137: plain autoencoder | 1.887 K | 1.884 K | 1.8797 |
| Seed 137: Earth/cloud split | 1.888 K | 1.786 K | 1.7824 |

Each metric uses one fixed spatial tile per held-out frame across 11 September days. Reconstruction error is not cloud-removal error. The reference term lowered seed 42's structural mismatch by about 10.6% relative to the alignment-disabled comparison, while worsening reconstruction. This supports an effect on the representation; it does not establish physical separation.

![Full India example](outputs/india_decomposition.jpg)

Neither split head collapsed to a spatially constant code under the masked 0.001-standard-deviation diagnostic. Both changed across successive scans at the same location, including the nominal Earth head. Distinct and varying codes alone do not establish their intended semantics.

In a controlled diagnostic, a different October morning patch was artificially cooled by 30 K inside an ellipse. After setting the cloud code to zero, errors against the original patch were **24.58 K and 25.12 K**. The nearby clear-reference template scored 0.82 K and 0.65 K on this same-day comparison. The model retained most of the anomaly: it failed this surface-recovery diagnostic. The template result cannot be extrapolated to July–September.

![Synthetic recovery diagnostic](outputs/synthetic_probe.jpg)

The practical result is a runnable, tested experimental pipeline with two 64-channel spatial latent maps, frozen reference embeddings, resumable checkpoints, geolocation, and evaluation artifacts. The first weights are useful for investigating the hypothesis, not as a validated cloud-removal product. Further separation work needs stronger supervision or constraints, such as cloud masks and several clear observations of matched locations and local times; architecture and loss changes should be evaluated in a new experiment.

The October prior occurs after the training/test period. This is a retrospective representation experiment, not a historical forecasting backtest. No cloud-motion forecasting was implemented in this stage.

- [Commands and architecture](README.md)
- [Full numerical report](outputs/RESULTS.md)
- [All metrics](outputs/metrics.json)
- Primary split checkpoint and India latent arrays stay local (too large for this public copy)

Verification: 20 automated tests passed, real CPU and GPU optimization passed, completed-run resumption passed, and all five selected models completed held-out evaluation. Independent code review findings were addressed with checkpoint-interruption, teacher-identity, projection, masked-diagnostic, temporal-gap, and smoke-report regression coverage.
