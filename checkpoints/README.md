# Checkpoints

Regional CloudVAE weights from the Patnagarh cold-weighted / polish runs (Nov–Dec 2026).  
Stored with **Git LFS** (`*.pt`).

## Files

| file | update | true-val MAE (TIR1/TIR2/WV) | true-val cold-object recall | notes |
|---|---|---|---|---|
| `vae_polish_u56750.pt` | 56750 | **0.70 / 0.70 / 0.20 K** | **88.7%** (227/256) | Best recall after Dice+BCE polish. Gate needs ≥90%. |
| `vae_u55000.pt` | 55000 | 0.77 / 0.82 / 0.25 K | 87.5% (224/256) | Strongest November cold-core reconstructions; used for DiT v3. |

Gate target: MAE ≤ 1.0 K on all channels **and** object recall ≥ 0.90.  
Neither file is `vae_frozen.pt` (gate not fully passed).

## Load

```python
import torch
from cloud_latent_dit.vae import CloudVAE
from cloud_latent_dit.config import Config
from cloud_latent_dit.contracts import Normalization

ckpt = torch.load("checkpoints/vae_polish_u56750.pt", map_location="cpu", weights_only=False)
stats = Normalization(**ckpt["normalization"])
model = CloudVAE(Config(**ckpt["config"]), stats)
model.load_state_dict(ckpt["model"])
model.eval()
```

True-val numbers: frozen Sep 2026 validation (64 cases), `mae_source: validation`.  
See also `D:\cloud_final\README_VAE_DIT.md` on the training machine for the full experiment log.
