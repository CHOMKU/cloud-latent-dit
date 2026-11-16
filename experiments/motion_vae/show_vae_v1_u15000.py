"""Reconstruction from Motion VAE v1 best-cold checkpoint after 15000 updates."""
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
from train_motion_vae import MotionVAE, cached_case

cfg = Config.load(r"D:\cloud_final\configs\regional_latent_dit.json")
run = Path(r"D:\cloud_final\runs\latent_dit\regional_training")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
stats = Normalization(**json.loads((run / "normalization.json").read_text()))
scale = torch.tensor(stats.scale, device=device).view(1, 3, 1, 1)
manifest = load_manifest(Path(cfg.run_root) / "regional" / "manifest.json")
reader = make_reader(manifest, cfg, {"validation"})
cases = [c for c in frozen_cases(manifest, cfg, run, "validation", 64, reader, cfg.seed + 1) if cached_case(reader.cache, cfg, stats, manifest.sha256, c)]
data = RepresentationData(cases, reader, cfg, stats)


def load_model(path):
    model = MotionVAE().to(device).eval()
    payload = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(payload["model"])
    return model, int(payload.get("update", 0)), payload.get("cold_pixel_mae_k")


prev, prev_update, prev_cold = load_model(run / "motion_vae_u2000_best.pt")
best, best_update, best_cold = load_model(run / "motion_vae_u15000_best.pt")
last, last_update, _ = load_model(run / "motion_vae_u15000.pt")

coldest = []
for i in range(len(data)):
    kelvin = data[i]["kelvin"][0]
    valid = data[i]["valid"][0]
    if valid.any():
        coldest.append((float(np.nanmin(np.where(valid, kelvin, np.nan))), i))
coldest.sort()
chosen = [coldest[0][1], coldest[len(coldest) // 3][1], coldest[len(coldest) // 2][1]]


def reconstruct(model, batch):
    with torch.no_grad():
        code = model.encode(batch["kelvin"], batch["valid"], batch["background"], batch["confidence"], scale)
        return model.decode(code, batch["background"], scale)[0, 0].detach().cpu().numpy()


fig, axes = plt.subplots(len(chosen), 4, figsize=(14.5, 3.4 * len(chosen)), dpi=120)
rows = []
for row, index in enumerate(chosen):
    batch = tensor_example(data[index], device)
    observed = batch["kelvin"][0, 0].detach().cpu().numpy()
    valid = batch["valid"][0, 0].detach().cpu().numpy().astype(bool)
    rec_prev = reconstruct(prev, batch)
    rec_best = reconstruct(best, batch)
    rec_last = reconstruct(last, batch)
    error = np.abs(rec_best - observed)
    mae = float(error[valid].mean())
    cold = valid & (observed < 245)
    cold_mae = float(error[cold].mean()) if cold.any() else None
    mae_prev = float(np.abs(rec_prev - observed)[valid].mean())
    mae_last = float(np.abs(rec_last - observed)[valid].mean())
    cold_prev = float(np.abs(rec_prev - observed)[cold].mean()) if cold.any() else None
    cold_last = float(np.abs(rec_last - observed)[cold].mean()) if cold.any() else None
    rows.append({
        "case": index,
        "mae_u2000_best": round(mae_prev, 2),
        "mae_u15000_best": round(mae, 2),
        "mae_u15000_last": round(mae_last, 2),
        "cold_u2000_best": None if cold_prev is None else round(cold_prev, 2),
        "cold_u15000_best": None if cold_mae is None else round(cold_mae, 2),
        "cold_u15000_last": None if cold_last is None else round(cold_last, 2),
    })
    panels = [
        (np.where(valid, observed, np.nan), "Observed TIR1", "turbo", 220, 300),
        (np.where(valid, rec_prev, np.nan), f"v1 u{prev_update}  MAE {mae_prev:.1f} K", "turbo", 220, 300),
        (np.where(valid, rec_best, np.nan), f"v1 best u{best_update}  MAE {mae:.1f} K", "turbo", 220, 300),
        (np.where(valid, error, np.nan), f"|best error| {mae:.1f} K" + (f"  cold {cold_mae:.1f} K" if cold_mae is not None else ""), "magma", 0, 12),
    ]
    for ax, (image, title, cmap, lo, hi) in zip(axes[row], panels):
        im = ax.imshow(image, cmap=cmap, vmin=lo, vmax=hi)
        ax.set_title(title)
        ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=0.046)
fig.suptitle(
    f"Motion VAE v1 reconstruction  ·  best u{best_update} (val cold {best_cold} K)  ·  last {last_update}  ·  vs u{prev_update}"
)
fig.tight_layout()
out = run / "motion_vae_u15000_reconstruction.png"
fig.savefig(out)
print(json.dumps({
    "png": str(out),
    "best_update": best_update,
    "best_checkpoint_cold": best_cold,
    "prev_update": prev_update,
    "prev_cold": prev_cold,
    "last_update": last_update,
    "rows": rows,
}))
