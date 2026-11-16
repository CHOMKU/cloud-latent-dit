"""Continue from the fine-tuned SD VAE: cut Earth vs cloud inside latent space.

Each stamp is encoded to 4 x 32 x 32. Every spatial cell is a 4-D vector.
A hyperplane in that 4-D space labels Earth vs cloud. We then:
  z_earth  = keep only Earth-side vectors, decode
  z_cloud  = keep only cloud-side vectors, decode
Decoder of Earth latents should paint the dark background; cloud latents the moving layer.

Run from D:\\cloud:
  python -u experiments/cloud_vae_latent_split.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from cloud_pretrained_vae_finetune import (
    OUT as VAE_OUT,
    PRETRAINED,
    SITE,
    encode_decode,
    gather_stamps,
    to_vis,
)

OUT = Path(r"D:\cloud\results\cloud_vae_latent_split_aug2026")
SHOW = (
    "05AUG2026_0400",
    "05AUG2026_0600",
    "18AUG2026_0800",
    "31AUG2026_0400",
    "31AUG2026_0600",
    "18AUG2026_0600",
)


def patch_means(rgb_m11, hz, wz):
    """Mean VIS and TIR1 of each 8x8 patch matching a 32x32 latent grid."""
    vis = (rgb_m11[:, 0] + 1.0) * 0.5
    tir = (rgb_m11[:, 1] + 1.0) * 0.5
    n, _, h, w = vis[:, None].shape[0], 1, vis.shape[1], vis.shape[2]
    vis = vis.reshape(n, hz, h // hz, wz, w // wz).mean(axis=(2, 4))
    tir = tir.reshape(n, hz, h // hz, wz, w // wz).mean(axis=(2, 4))
    return vis, tir


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUT.mkdir(parents=True, exist_ok=True)
    from diffusers import AutoencoderKL

    vae = AutoencoderKL.from_pretrained(PRETRAINED).to(device)
    ckpt = VAE_OUT / "sdvae_finetuned.pt"
    state = torch.load(ckpt, map_location=device, weights_only=True)
    vae.load_state_dict(state["state"])
    vae.eval()
    print(f"loaded {ckpt} on {device}", flush=True)

    x, names = gather_stamps()
    zs = []
    recs = []
    with torch.no_grad():
        for i in range(0, len(x), 4):
            xb = torch.from_numpy(x[i : i + 4]).to(device)
            rec, z = encode_decode(vae, xb)
            zs.append(z.cpu().numpy())
            recs.append(rec.cpu().numpy())
    z = np.concatenate(zs, axis=0)
    rec = np.concatenate(recs, axis=0)
    n, c, hz, wz = z.shape
    print(json.dumps({"n": n, "latent": [c, hz, wz]}), flush=True)

    vis_p, tir_p = patch_means(x, hz, wz)
    Z = z.transpose(0, 2, 3, 1).reshape(-1, c)
    vis_f = vis_p.reshape(-1)
    tir_f = tir_p.reshape(-1)

    rng = np.random.default_rng(0)
    idx = rng.choice(len(Z), size=min(80000, len(Z)), replace=False)
    scaler = StandardScaler()
    Zs = scaler.fit_transform(Z)
    gmm = GaussianMixture(n_components=2, covariance_type="full", random_state=0, n_init=4)
    gmm.fit(Zs[idx])
    hard = gmm.predict(Zs)
    # Cloud cluster: brighter VIS patches and colder TIR patches.
    means = []
    for k in (0, 1):
        m = hard == k
        means.append((float(vis_f[m].mean()), float(tir_f[m].mean())))
    cloud_id = int(np.argmax([v - t for v, t in means]))
    y = (hard == cloud_id).astype(np.int32)
    svm = LinearSVC(C=1.0, class_weight="balanced", max_iter=8000, dual="auto", random_state=0)
    svm.fit(Zs[idx], y[idx])
    score = svm.decision_function(Zs)
    w_norm = float(np.linalg.norm(svm.coef_[0]) + 1e-9)
    score = score / w_norm
    mask = (score > 0).reshape(n, hz, wz)

    pca = PCA(n_components=2, random_state=0)
    xy = pca.fit_transform(Zs[idx])
    fig, ax = plt.subplots(figsize=(6.8, 5.8), constrained_layout=True)
    yy = y[idx]
    ax.scatter(xy[yy == 0, 0], xy[yy == 0, 1], s=3, c="#4c4c4c", alpha=0.3, label="Earth latent")
    ax.scatter(xy[yy == 1, 0], xy[yy == 1, 1], s=3, c="#d62728", alpha=0.3, label="Cloud latent")
    ax.set_title("VAE 4-D latent cells (PCA-2). Hyperplane cut in 4-D, this is the shadow.")
    ax.legend(markerscale=4)
    fig.savefig(OUT / "latent_4d_pca.png", dpi=140)
    plt.close(fig)

    acc = float(svm.score(Zs[idx], yy))
    cloud_frac = float(mask.mean())

    def decode_masked(zi, keep_cloud: bool):
        zz = zi.copy()
        m = mask[np.newaxis]  # not used
        return zz

    # Per-stamp decode with spatial latent mask.
    want = []
    for key in SHOW:
        for i, name in enumerate(names):
            if key in name:
                want.append(i)
                break

    rows = []
    with torch.no_grad():
        for i in want:
            zi = z[i]
            m = mask[i]
            z_e = zi * (~m)[None]
            z_c = zi * m[None]
            xb = torch.from_numpy(zi[None]).to(device)
            xe = torch.from_numpy(z_e[None]).to(device)
            xc = torch.from_numpy(z_c[None]).to(device)
            full = rec[i]
            earth = vae.decode(xe).sample[0].cpu().numpy()
            cloud = vae.decode(xc).sample[0].cpu().numpy()
            vis_in = to_vis(x[i])
            vis_full = to_vis(full)
            vis_e = to_vis(earth)
            vis_c = to_vis(cloud)
            residual = np.clip(vis_in - vis_e, 0, 1)

            fig, axes = plt.subplots(1, 6, figsize=(16.8, 3.15), constrained_layout=True)
            panels = [
                (vis_in, "input VIS"),
                (vis_full, "decode all latent"),
                (vis_e, "decode Earth latent only"),
                (vis_c, "decode cloud latent only"),
                (residual, "input − Earth decode"),
                (np.kron(m.astype(float), np.ones((8, 8))), "cloud cells in latent"),
            ]
            for ax, (img, title) in zip(axes, panels):
                ax.imshow(img, cmap="gray" if "latent" not in title else "gray", vmin=0, vmax=1, origin="upper")
                ax.set_title(title, fontsize=8)
                ax.axis("off")
            fig.suptitle(names[i], fontsize=10)
            png = OUT / f"{names[i]}_vae_split.png"
            fig.savefig(png, dpi=130)
            plt.close(fig)
            np.savez_compressed(
                png.with_suffix(".npz"),
                vis_in=vis_in.astype(np.float32),
                vis_recon=vis_full.astype(np.float32),
                vis_earth=vis_e.astype(np.float32),
                vis_cloud=vis_c.astype(np.float32),
                residual=residual.astype(np.float32),
                latent_cloud_mask=m.astype(np.uint8),
            )
            rec_mse = float(np.mean((vis_in - vis_full) ** 2))
            rows.append(
                {
                    "name": names[i],
                    "png": str(png),
                    "recon_mse": rec_mse,
                    "latent_cloud_frac": float(m.mean()),
                    "residual_mean": float(residual.mean()),
                }
            )
            print(json.dumps(rows[-1], indent=2), flush=True)

    info = {
        "idea": "Fine-tuned SD VAE latent (4-D per cell) split by GMM+SVM hyperplane; decode Earth cells vs cloud cells.",
        "site": SITE,
        "n_stamps": n,
        "latent_shape": [c, hz, wz],
        "svm_acc_vs_gmm": acc,
        "overall_cloud_cell_frac": cloud_frac,
        "cluster_patch_means": {"0": means[0], "1": means[1], "cloud_id": cloud_id},
        "hyperplane_weights_on_4_latent_channels": svm.coef_[0].tolist(),
        "examples": rows,
        "output": str(OUT),
    }
    (OUT / "SUMMARY.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    lines = [
        "# VAE latent split: Earth cells vs cloud cells",
        "",
        "Pretrained VAE encodes the stamp. A hyperplane in the **4-D latent** marks each 32×32 cell as Earth or cloud.",
        "Decoder of Earth cells → background. Decoder of cloud cells → cloud. Residual = input − Earth decode.",
        "",
        f"- SVM vs GMM labels: **{100*acc:.1f}%**",
        f"- Cloud cells overall: **{100*cloud_frac:.1f}%**",
        "",
        "| Stamp | Recon MSE | Cloud cell frac | Residual mean |",
        "|---|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['name']} | {r['recon_mse']:.4f} | {r['latent_cloud_frac']:.2f} | {r['residual_mean']:.3f} |"
        )
    lines += ["", f"Output: `{OUT}`"]
    (OUT / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print((OUT / "SUMMARY.md").read_text(encoding="utf-8"), flush=True)


if __name__ == "__main__":
    main()
