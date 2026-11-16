"""Reconstruction examples from the update-1400 band-group VAE."""
import json
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from cloud_latent_dit.archive import load_manifest
from cloud_latent_dit.config import Config
from cloud_latent_dit.contracts import Normalization
from cloud_latent_dit.learning_data import RepresentationData, frozen_cases, make_reader, tensor_example
from train_motion_vae import cached_case
from train_motion_vae_v2 import BandGroupMotionVAE

cfg = Config.load(r"D:\cloud_final\configs\regional_latent_dit.json")
run = Path(r"D:\cloud_final\runs\latent_dit\regional_training")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
stats = Normalization(**json.loads((run / "normalization.json").read_text()))
scale = torch.tensor(stats.scale, device=device).view(1, 3, 1, 1)
manifest = load_manifest(Path(cfg.run_root) / "regional" / "manifest.json")
reader = make_reader(manifest, cfg, {"validation"})
cases = [c for c in frozen_cases(manifest, cfg, run, "validation", 64, reader, cfg.seed + 1) if cached_case(reader.cache, cfg, stats, manifest.sha256, c)]
data = RepresentationData(cases, reader, cfg, stats)
model = BandGroupMotionVAE().to(device).eval()
model.load_state_dict(torch.load(run / "motion_vae_v2_u1400.pt", map_location=device, weights_only=False)["model"])
coldest = []
with torch.no_grad():
    for i in range(len(data)):
        kelvin = data[i]["kelvin"][0]
        valid = data[i]["valid"][0]
        if valid.any():
            coldest.append((float(np.nanmin(np.where(valid, kelvin, np.nan))), i))
coldest.sort()
chosen = [coldest[0][1], coldest[len(coldest) // 3][1], coldest[len(coldest) // 2][1]]
fig, axes = plt.subplots(len(chosen), 3, figsize=(11, 3.4 * len(chosen)), dpi=120)
rows = []
for row, index in enumerate(chosen):
    batch = tensor_example(data[index], device)
    with torch.no_grad():
        code = model.encode(batch["kelvin"], batch["valid"], batch["background"], batch["confidence"], scale)
        recon = model.decode(code, batch["background"], scale)[0, 0].detach().cpu().numpy()
    observed = batch["kelvin"][0, 0].detach().cpu().numpy()
    valid = batch["valid"][0, 0].detach().cpu().numpy().astype(bool)
    error = np.abs(recon - observed)
    mae = float(error[valid].mean())
    cold = valid & (observed < 245)
    cold_mae = float(error[cold].mean()) if cold.any() else None
    rows.append({"case": index, "mae_k": round(mae, 2), "cold_pixel_mae_k": None if cold_mae is None else round(cold_mae, 2)})
    panels = [
        (np.where(valid, observed, np.nan), "Observed TIR1", "turbo", 220, 300),
        (np.where(valid, recon, np.nan), "v2 update 1400", "turbo", 220, 300),
        (np.where(valid, error, np.nan), f"|error| {mae:.1f} K" + (f"  cold {cold_mae:.1f} K" if cold_mae is not None else ""), "magma", 0, 12),
    ]
    for ax, (image, title, cmap, lo, hi) in zip(axes[row], panels):
        im = ax.imshow(image, cmap=cmap, vmin=lo, vmax=hi)
        ax.set_title(title)
        ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=0.046)
fig.suptitle("Motion VAE v2, update 1400 reconstruction")
fig.tight_layout()
out = run / "motion_vae_v2_u1400_reconstruction.png"
fig.savefig(out)
print(json.dumps({"png": str(out), "rows": rows}))
