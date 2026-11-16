"""Fine-tune a pretrained 3-channel VAE on INSAT stamps, then split Earth vs cloud latents.

Uses Stable Diffusion AutoencoderKL (RGB, already trained on a huge image set).
We pack three satellite channels into RGB:
  R = VIS albedo, G = TIR1 BT, B = TIR2 BT
then fine-tune on August Kantabanji crops (too few images to train a VAE from scratch).

Encoder -> 4 latent feature maps -> decoder should return the same stamp.
Zeroing latent channels shows which maps paint Earth vs cloud.

Run from D:\\cloud:
  python -u experiments/cloud_pretrained_vae_finetune.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from cloud_denoise_extract import (
    RAW_3SIMG,
    ROOT,
    SITE,
    apply_lut,
    load_crop,
    parse_name_time,
    resample,
    site_crop_indices,
)

OUT = ROOT / "results/cloud_pretrained_vae_aug2026"
PRETRAINED = "stabilityai/sd-vae-ft-mse"
SLOTS = ("0400", "0600", "0800")
SIZE = 256
EPOCHS = 12
BATCH = 2
LR = 1e-5
SEED = 0


def load_three(path: Path, pixels: int = SIZE):
    """VIS albedo, TIR1 K, TIR2 K on the site crop."""
    import h5py

    with h5py.File(path, "r") as f:
        rows, cols = site_crop_indices(f, extent_km=400.0, pixels=pixels)
        vis_c = resample(apply_lut(f["IMG_VIS"][0], f["IMG_VIS_ALBEDO"][...],
                                   int(np.asarray(f["IMG_VIS"].attrs["_FillValue"]).squeeze())), rows, cols)
        t1_c = resample(apply_lut(f["IMG_TIR1"][0], f["IMG_TIR1_TEMP"][...],
                                  int(np.asarray(f["IMG_TIR1"].attrs["_FillValue"]).squeeze())), rows, cols)
        t2_c = resample(apply_lut(f["IMG_TIR2"][0], f["IMG_TIR2_TEMP"][...],
                                  int(np.asarray(f["IMG_TIR2"].attrs["_FillValue"]).squeeze())), rows, cols)
    return vis_c, t1_c, t2_c


def pack_rgb(vis, t1, t2):
    """Map 3 satellite channels to [0,1] RGB-like, then SD VAE range [-1,1]."""
    r = np.clip(vis / 80.0, 0, 1)
    g = np.clip((t1 - 200.0) / 110.0, 0, 1)
    b = np.clip((t2 - 200.0) / 110.0, 0, 1)
    rgb = np.stack([r, g, b], axis=0).astype(np.float32)
    rgb = np.nan_to_num(rgb, nan=0.0)
    return rgb * 2.0 - 1.0


def gather_stamps():
    cache = OUT / "stamps3_cache.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        return z["x"], z["names"].tolist()
    xs, names = [], []
    files = [p for p in sorted(RAW_3SIMG.rglob("3SIMG_*_L1C_ASIA_MER_V01R00.h5"))
             if parse_name_time(p.name).strftime("%H%M") in SLOTS]
    print(f"candidate hdf {len(files)}", flush=True)
    for p in files:
        try:
            vis, t1, t2 = load_three(p)
        except (OSError, KeyError, ValueError) as err:
            print(f"  skip {p.name}: {err}", flush=True)
            continue
        if np.isfinite(vis).mean() < 0.5 or float(np.nanmedian(vis)) < 5:
            continue
        xs.append(pack_rgb(vis, t1, t2))
        names.append(p.stem)
    x = np.stack(xs)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, x=x, names=np.array(names))
    return x, names


class StampSet(Dataset):
    def __init__(self, x, augment=True):
        self.x = x
        self.augment = augment

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        t = torch.from_numpy(self.x[i])
        if self.augment:
            if torch.rand(1).item() < 0.5:
                t = torch.flip(t, dims=[2])
            if torch.rand(1).item() < 0.5:
                t = torch.flip(t, dims=[1])
            k = int(torch.randint(0, 4, (1,)).item())
            if k:
                t = torch.rot90(t, k, dims=[1, 2])
        return t


def to_vis(rgb_m11):
    """First channel back to 0-1 VIS-like for plots."""
    return np.clip((rgb_m11[0] + 1.0) * 0.5, 0, 1)


@torch.no_grad()
def encode_decode(vae, batch):
    posterior = vae.encode(batch).latent_dist
    z = posterior.mode()
    rec = vae.decode(z).sample
    return rec, z


def main():
    import argparse

    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--eval-only", action="store_true", help="Skip training; load fine-tuned checkpoint")
    args = ap.parse_args()

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device {device}", flush=True)

    from diffusers import AutoencoderKL

    print(f"loading pretrained {PRETRAINED}", flush=True)
    vae = AutoencoderKL.from_pretrained(PRETRAINED)
    vae = vae.to(device)
    ckpt = OUT / "sdvae_finetuned.pt"
    log = []

    x, names = gather_stamps()
    print(json.dumps({"n_stamps": len(names), "shape": list(x.shape), "site": SITE, "pretrained": PRETRAINED}), flush=True)

    if args.eval_only:
        if not ckpt.exists():
            raise FileNotFoundError(ckpt)
        state = torch.load(ckpt, map_location=device, weights_only=True)
        vae.load_state_dict(state["state"])
        print(f"loaded fine-tuned weights {ckpt}", flush=True)
    else:
        vae.train()
        loader = DataLoader(StampSet(x, augment=True), batch_size=BATCH, shuffle=True, drop_last=True)
        opt = torch.optim.AdamW(vae.parameters(), lr=LR)
        for epoch in range(1, EPOCHS + 1):
            tot = n = 0
            for xb in loader:
                xb = xb.to(device)
                posterior = vae.encode(xb).latent_dist
                z = posterior.sample()
                rec = vae.decode(z).sample
                rec = rec.clamp(-1, 1)
                loss = F.mse_loss(rec, xb)
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += float(loss.detach()) * len(xb)
                n += len(xb)
            row = {"epoch": epoch, "recon_mse": tot / max(n, 1)}
            log.append(row)
            print(json.dumps(row), flush=True)
        torch.save({"state": vae.state_dict(), "pretrained": PRETRAINED, "size": SIZE}, ckpt)

    vae.eval()
    # Reconstruction panel vs frozen-quality on a few known days.
    want = []
    for key in ("05AUG2026_0400", "05AUG2026_0600", "18AUG2026_0800", "31AUG2026_0400"):
        for i, n in enumerate(names):
            if key in n:
                want.append(i)
                break
    if len(want) < 4:
        want = list(range(min(4, len(names))))

    with torch.no_grad():
        xb = torch.from_numpy(x[want]).to(device)
        rec, z = encode_decode(vae, xb)
        rec_np = rec.cpu().numpy()
        z_np = z.cpu().numpy()
        src = x[want]

    k = len(want)
    fig, axes = plt.subplots(2, k, figsize=(3.2 * k, 6.4), constrained_layout=True)
    for j in range(k):
        axes[0, j].imshow(to_vis(src[j]), cmap="gray", vmin=0, vmax=1, origin="upper")
        axes[0, j].set_title(names[want[j]][6:20], fontsize=8)
        axes[0, j].axis("off")
        axes[1, j].imshow(to_vis(rec_np[j]), cmap="gray", vmin=0, vmax=1, origin="upper")
        axes[1, j].axis("off")
    axes[0, 0].set_ylabel("input VIS")
    axes[1, 0].set_ylabel("pretrained-VAE decode")
    fig.suptitle("Fine-tuned SD VAE: encoder -> latent -> decoder (should match the stamp)")
    fig.savefig(OUT / "reconstructions.png", dpi=140)
    plt.close(fig)
    mse = float(np.mean([(to_vis(src[j]) - to_vis(rec_np[j])) ** 2 for j in range(k)]))

    # Latent channel decode: keep one of 4 channels, zero the rest.
    n_lat = z_np.shape[1]
    fig, axes = plt.subplots(k, n_lat + 1, figsize=(2.4 * (n_lat + 1), 2.4 * k), constrained_layout=True)
    channel_scores = np.zeros(n_lat)
    with torch.no_grad():
        for row, j in enumerate(range(k)):
            axes[row, 0].imshow(to_vis(src[j]), cmap="gray", vmin=0, vmax=1, origin="upper")
            axes[row, 0].set_ylabel(names[want[j]][6:18], fontsize=7)
            axes[row, 0].set_title("input" if row == 0 else "", fontsize=8)
            axes[row, 0].axis("off")
            zj = z[j : j + 1]
            for c in range(n_lat):
                zc = torch.zeros_like(zj)
                zc[:, c] = zj[:, c]
                img = vae.decode(zc).sample[0].cpu().numpy()
                vis = to_vis(img)
                axes[row, c + 1].imshow(vis, cmap="gray", vmin=0, vmax=1, origin="upper")
                axes[row, c + 1].axis("off")
                if row == 0:
                    axes[row, c + 1].set_title(f"latent ch{c}", fontsize=8)
                # Cloud-like: brighter VIS (and this channel's decode contrast)
                channel_scores[c] += float(vis.mean() - to_vis(src[j]).mean())
    fig.suptitle("Each column = one latent channel decoded alone. Some paint cloud, some Earth/background.")
    fig.savefig(OUT / "latent_channels.png", dpi=140)
    plt.close(fig)

    order = np.argsort(-channel_scores)
    cloud_ch = [int(i) for i in order[:2]]
    earth_ch = [int(i) for i in order[-2:]]

    # Split decode: keep only cloud channels vs only earth channels.
    with torch.no_grad():
        for j, idx in enumerate(want):
            zj = z[j : j + 1]
            z_cloud = torch.zeros_like(zj)
            z_earth = torch.zeros_like(zj)
            z_cloud[:, cloud_ch] = zj[:, cloud_ch]
            z_earth[:, earth_ch] = zj[:, earth_ch]
            full = rec_np[j]
            cloud = vae.decode(z_cloud).sample[0].cpu().numpy()
            earth = vae.decode(z_earth).sample[0].cpu().numpy()
            fig, axes = plt.subplots(1, 4, figsize=(12.8, 3.4), constrained_layout=True)
            axes[0].imshow(to_vis(src[j]), cmap="gray", vmin=0, vmax=1, origin="upper")
            axes[0].set_title("input VIS")
            axes[1].imshow(to_vis(full), cmap="gray", vmin=0, vmax=1, origin="upper")
            axes[1].set_title("full latent decode")
            axes[2].imshow(to_vis(earth), cmap="gray", vmin=0, vmax=1, origin="upper")
            axes[2].set_title(f"Earth channels {earth_ch}")
            axes[3].imshow(to_vis(cloud), cmap="gray", vmin=0, vmax=1, origin="upper")
            axes[3].set_title(f"Cloud channels {cloud_ch}")
            for ax in axes:
                ax.axis("off")
            fig.suptitle(names[idx])
            outp = OUT / f"{names[idx]}_earth_vs_cloud_latents.png"
            fig.savefig(outp, dpi=140)
            plt.close(fig)
            np.savez_compressed(
                outp.with_suffix(".npz"),
                input_rgb=src[j],
                recon=full,
                earth=earth,
                cloud=cloud,
                latent=z_np[j],
                cloud_channels=np.array(cloud_ch),
                earth_channels=np.array(earth_ch),
            )

    summary = {
        "idea": "Pretrained SD VAE (3-ch) fine-tuned on INSAT VIS+TIR1+TIR2. Decode each of 4 latent maps to see Earth vs cloud.",
        "pretrained": PRETRAINED,
        "n_stamps": len(names),
        "epochs": EPOCHS,
        "lr": LR,
        "recon_mse_vis": mse,
        "cloud_latent_channels": cloud_ch,
        "earth_latent_channels": earth_ch,
        "channel_scores_mean_vis_delta": channel_scores.tolist(),
        "training": log,
        "checkpoint": str(ckpt),
        "output": str(OUT),
    }
    (OUT / "SUMMARY.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lines = [
        "# Pretrained VAE fine-tuned on 3 satellite channels",
        "",
        f"Base model: `{PRETRAINED}` (RGB autoencoder). Packed **VIS, TIR1, TIR2** as the 3 channels.",
        f"Fine-tuned on **{len(names)}** August stamps (flips/rotations). Too little data to train a VAE from scratch.",
        "",
        f"- VIS reconstruction MSE: **{mse:.4f}**",
        f"- Cloud-like latent channels: `{cloud_ch}`",
        f"- Earth-like latent channels: `{earth_ch}`",
        "",
        "Look at `reconstructions.png` (input vs decode) and `latent_channels.png` (one hidden map at a time).",
        f"Output: `{OUT}`",
    ]
    (OUT / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print((OUT / "SUMMARY.md").read_text(encoding="utf-8"), flush=True)


if __name__ == "__main__":
    main()
