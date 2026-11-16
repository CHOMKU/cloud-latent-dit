"""VIS/TIR autoencoder: encode stamp -> latent -> decode back.

Then sweep each hidden dimension through the decoder:
  some dims paint Earth/background, some paint cloud.
Zeroing the cloud dims should decode land; zeroing Earth dims should decode cloud.

Run from D:\\cloud:
  python -u experiments/cloud_vae_latent.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from cloud_denoise_extract import RAW_3SIMG, ROOT, SITE, load_crop, parse_name_time

OUT = ROOT / "results/cloud_vae_latent_aug2026"
SLOTS = ("0400", "0600", "0800")
PIXELS = 128
LATENT = 16
EPOCHS = 80
BATCH = 8
SEED = 0
BETA = 0.0  # plain autoencoder: decoder must copy the stamp; KL off for this demo


class ConvVAE(nn.Module):
    def __init__(self, latent=LATENT, ch=2):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(ch, 32, 4, 2, 1), nn.ReLU(inplace=True),   # 64
            nn.Conv2d(32, 64, 4, 2, 1), nn.ReLU(inplace=True),   # 32
            nn.Conv2d(64, 128, 4, 2, 1), nn.ReLU(inplace=True),  # 16
            nn.Conv2d(128, 256, 4, 2, 1), nn.ReLU(inplace=True), # 8
        )
        self.mu = nn.Linear(256 * 8 * 8, latent)
        self.logvar = nn.Linear(256 * 8 * 8, latent)
        self.fc = nn.Linear(latent, 256 * 8 * 8)
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, 2, 1), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, ch, 4, 2, 1), nn.Sigmoid(),
        )

    def encode(self, x):
        h = self.enc(x).flatten(1)
        return self.mu(h), self.logvar(h)

    def reparam(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        return mu + std * torch.randn_like(std)

    def decode(self, z):
        h = self.fc(z).view(z.size(0), 256, 8, 8)
        return self.dec(h)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparam(mu, logvar)
        return self.decode(z), mu, logvar


def downsample(field, n=PIXELS):
    x = np.nan_to_num(field, nan=float(np.nanmedian(field)))
    t = torch.from_numpy(x[None, None].astype(np.float32))
    y = F.interpolate(t, size=(n, n), mode="bilinear", align_corners=False)
    return y[0, 0].numpy()


def load_stamps():
    vis_all, tir_all, names = [], [], []
    files = []
    for p in sorted(RAW_3SIMG.rglob("3SIMG_*_L1C_ASIA_MER_V01R00.h5")):
        t = parse_name_time(p.name)
        if t.strftime("%H%M") not in SLOTS:
            continue
        files.append(p)
    print(f"candidate hdf {len(files)}", flush=True)
    for p in files:
        try:
            vis, tir = load_crop(p, extent_km=400.0, pixels=256)
        except (OSError, KeyError, ValueError) as err:
            print(f"  skip {p.name}: {err}", flush=True)
            continue
        if np.isfinite(vis).mean() < 0.5 or float(np.nanmedian(vis)) < 5:
            continue
        vis_all.append(downsample(vis))
        tir_all.append(downsample(tir))
        names.append(p.stem)
    vis = np.stack(vis_all)
    tir = np.stack(tir_all)
    return vis, tir, names


def normalize(vis, tir):
    vis_n = np.clip(vis / 80.0, 0, 1)
    tir_n = np.clip((tir - 200.0) / 110.0, 0, 1)
    x = np.stack([vis_n, tir_n], axis=1).astype(np.float32)
    return x


def vae_loss(recon, x, mu, logvar, beta=BETA):
    rec = F.mse_loss(recon, x, reduction="mean")
    kld = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    return rec + beta * kld, rec, kld


def train(model, loader, device):
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    model.train()
    log = []
    for epoch in range(1, EPOCHS + 1):
        tot = rec_t = kld_t = 0.0
        n = 0
        for (xb,) in loader:
            xb = xb.to(device)
            opt.zero_grad()
            recon, mu, logvar = model(xb)
            loss, rec, kld = vae_loss(recon, xb, mu, logvar)
            loss.backward()
            opt.step()
            tot += float(loss.detach()) * len(xb)
            rec_t += float(rec.detach()) * len(xb)
            kld_t += float(kld.detach()) * len(xb)
            n += len(xb)
        row = {"epoch": epoch, "loss": tot / n, "recon": rec_t / n, "kld": kld_t / n}
        log.append(row)
        if epoch == 1 or epoch % 5 == 0 or epoch == EPOCHS:
            print(json.dumps(row), flush=True)
    return log


@torch.no_grad()
def reconstruct_panel(model, x, names, idx, device, path):
    model.eval()
    xb = torch.from_numpy(x[idx]).to(device)
    recon, mu, _ = model(xb)
    rec = recon.cpu().numpy()
    src = x[idx]
    k = len(idx)
    fig, axes = plt.subplots(2, k, figsize=(3.1 * k, 6.2), constrained_layout=True)
    for j in range(k):
        axes[0, j].imshow(src[j, 0], cmap="gray", vmin=0, vmax=1, origin="upper")
        axes[0, j].set_title(names[idx[j]][6:20], fontsize=8)
        axes[0, j].axis("off")
        axes[1, j].imshow(rec[j, 0], cmap="gray", vmin=0, vmax=1, origin="upper")
        axes[1, j].axis("off")
    axes[0, 0].set_ylabel("input VIS")
    axes[1, 0].set_ylabel("decoded VIS")
    fig.suptitle("Encoder -> latent -> decoder should return the same stamp")
    fig.savefig(path, dpi=140)
    plt.close(fig)
    mse = float(np.mean((src[:, 0] - rec[:, 0]) ** 2))
    return mse, rec, mu.cpu().numpy()


@torch.no_grad()
def traverse(model, mu_ref, device, path):
    """For each latent dim, decode mu ± 2.5 on that axis only."""
    model.eval()
    rows = LATENT
    cols = 5
    scales = np.linspace(-2.5, 2.5, cols)
    fig, axes = plt.subplots(rows, cols, figsize=(1.7 * cols, 1.55 * rows), constrained_layout=True)
    effects = []
    z0 = torch.from_numpy(mu_ref[None].astype(np.float32)).to(device)
    base = model.decode(z0)[0].cpu().numpy()
    for i in range(LATENT):
        vis_means = []
        tir_means = []
        for c, s in enumerate(scales):
            z = z0.clone()
            z[0, i] = s
            img = model.decode(z)[0].cpu().numpy()
            axes[i, c].imshow(img[0], cmap="gray", vmin=0, vmax=1, origin="upper")
            axes[i, c].axis("off")
            if c == 0:
                axes[i, c].set_ylabel(f"z{i}", fontsize=8)
            if i == 0:
                axes[i, c].set_title(f"{s:+.1f}", fontsize=8)
            vis_means.append(float(img[0].mean()))
            tir_means.append(float(img[1].mean()))
        dvis = vis_means[-1] - vis_means[0]
        dtir = tir_means[-1] - tir_means[0]
        # Cloud dim: brighter VIS and/or colder TIR as the dim increases.
        cloudish = dvis - dtir
        effects.append({"dim": i, "dVIS": dvis, "dTIR": dtir, "cloudish": cloudish})
    fig.suptitle("Each row = one hidden variable. Columns = that value from -2.5 to +2.5\n"
                 "Watch which rows turn into cloud vs dark Earth")
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return effects, base


@torch.no_grad()
def split_decode(model, mu, cloud_dims, earth_dims, device, name, path):
    model.eval()
    z = torch.from_numpy(mu[None].astype(np.float32)).to(device)
    full = model.decode(z)[0].cpu().numpy()
    z_e = z.clone()
    z_e[0, cloud_dims] = 0
    earth = model.decode(z_e)[0].cpu().numpy()
    z_c = z.clone()
    z_c[0, earth_dims] = 0
    cloud = model.decode(z_c)[0].cpu().numpy()
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.6), constrained_layout=True)
    titles = [
        ("Decoded VIS (all latents)", full[0]),
        ("Earth latents only (cloud dims=0)", earth[0]),
        ("Cloud latents only (Earth dims=0)", cloud[0]),
        ("Decoded TIR (all)", full[1]),
        ("Earth latents TIR", earth[1]),
        ("Cloud latents TIR", cloud[1]),
    ]
    cmaps = ["gray", "gray", "gray", "gray_r", "gray_r", "gray_r"]
    for ax, (title, img), cmap in zip(axes.ravel(), titles, cmaps):
        ax.imshow(img, cmap=cmap, vmin=0, vmax=1, origin="upper")
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    fig.suptitle(name)
    fig.savefig(path, dpi=140)
    plt.close(fig)
    np.savez_compressed(
        path.with_suffix(".npz"),
        recon_vis=full[0], recon_tir=full[1],
        earth_vis=earth[0], earth_tir=earth[1],
        cloud_vis=cloud[0], cloud_tir=cloud[1],
        mu=mu, cloud_dims=np.array(cloud_dims), earth_dims=np.array(earth_dims),
    )


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device {device}", flush=True)

    cache = OUT / "stamps_cache.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        vis, tir, names = z["vis"], z["tir"], z["names"].tolist()
        print(f"loaded stamp cache {cache}", flush=True)
    else:
        vis, tir, names = load_stamps()
        np.savez_compressed(cache, vis=vis, tir=tir, names=np.array(names))
    x = normalize(vis, tir)
    print(json.dumps({"n_stamps": len(names), "shape": list(x.shape), "site": SITE}), flush=True)
    ds = TensorDataset(torch.from_numpy(x))
    loader = DataLoader(ds, batch_size=BATCH, shuffle=True, drop_last=False)

    model = ConvVAE(LATENT, ch=2).to(device)
    log = train(model, loader, device)
    ckpt = OUT / "vae.pt"
    torch.save({"state": model.state_dict(), "latent": LATENT, "pixels": PIXELS}, ckpt)

    # Reconstruction of a few stamps spanning clear / mixed / overcast if present.
    want = []
    for key in ("05AUG2026_0400", "05AUG2026_0600", "18AUG2026_0800", "31AUG2026_0400"):
        for i, n in enumerate(names):
            if key in n:
                want.append(i)
                break
    if len(want) < 4:
        want = list(range(min(4, len(names))))
    mse, rec, mu = reconstruct_panel(model, x, names, want, device, OUT / "reconstructions.png")

    mu_mean = mu.mean(axis=0)
    effects, _ = traverse(model, mu_mean, device, OUT / "latent_dim_sweep.png")
    effects_sorted = sorted(effects, key=lambda r: r["cloudish"], reverse=True)
    n_cloud = max(3, LATENT // 3)
    cloud_dims = [r["dim"] for r in effects_sorted[:n_cloud]]
    earth_dims = [r["dim"] for r in effects_sorted[-n_cloud:]]

    for i, j in zip(want, range(len(want))):
        split_decode(
            model,
            mu[j],
            cloud_dims,
            earth_dims,
            device,
            names[i],
            OUT / f"{names[i]}_earth_vs_cloud_latents.png",
        )

    summary = {
        "idea": "Conv VAE encodes VIS+TIR stamp to 16 hidden variables and decodes back. Sweeping each variable shows Earth vs cloud factors.",
        "n_stamps": len(names),
        "latent": LATENT,
        "recon_mse_vis": mse,
        "checkpoint": str(ckpt),
        "cloud_dims_high_to_low": cloud_dims,
        "earth_dims_low_cloudish": earth_dims,
        "dim_effects": effects_sorted,
        "training": log[-1],
        "output": str(OUT),
    }
    (OUT / "SUMMARY.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lines = [
        "# VAE: same image out, then split Earth vs cloud latents",
        "",
        "Encoder compresses each satellite stamp to **16 hidden variables**.",
        "Decoder should return the same image (see `reconstructions.png`).",
        "Sweeping one variable at a time (`latent_dim_sweep.png`) shows which hidden numbers paint **cloud** vs **dark Earth**.",
        "",
        f"- Stamps trained: **{len(names)}** August 3SIMG VIS+TIR crops",
        f"- Reconstruction VIS MSE: **{mse:.4f}** (on 0–1 albedo scale)",
        f"- Cloud-like dims: `{cloud_dims}`",
        f"- Earth-like dims: `{earth_dims}`",
        "",
        "| dim | ΔVIS (high-low) | ΔTIR | cloudish score |",
        "|---:|---:|---:|---:|",
    ]
    for r in effects_sorted:
        lines.append(f"| z{r['dim']} | {r['dVIS']:+.3f} | {r['dTIR']:+.3f} | {r['cloudish']:+.3f} |")
    lines += [
        "",
        "Then: keep only Earth dims → decoder paints background; keep only cloud dims → decoder paints cloud.",
        f"Output: `{OUT}`",
    ]
    (OUT / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print((OUT / "SUMMARY.md").read_text(encoding="utf-8"), flush=True)


if __name__ == "__main__":
    main()
