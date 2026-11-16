"""Show that cloud is a region in latent space, not one whole VAE channel.

For each of the 4 VAE maps: Earth-cell vs cloud-cell activations.
Then decode each channel on Earth cells vs on cloud cells.

Run from D:\\cloud:
  python -u experiments/cloud_vae_channel_vs_cloud.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from cloud_pretrained_vae_finetune import (
    OUT as VAE_OUT,
    PRETRAINED,
    encode_decode,
    gather_stamps,
    to_vis,
)
from cloud_vae_latent_split import SHOW, patch_means

OUT = Path(r"D:\cloud\results\cloud_vae_channel_vs_cloud_aug2026")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUT.mkdir(parents=True, exist_ok=True)
    from diffusers import AutoencoderKL

    vae = AutoencoderKL.from_pretrained(PRETRAINED).to(device)
    state = torch.load(VAE_OUT / "sdvae_finetuned.pt", map_location=device, weights_only=True)
    vae.load_state_dict(state["state"])
    vae.eval()

    x, names = gather_stamps()
    zs, recs = [], []
    with torch.no_grad():
        for i in range(0, len(x), 4):
            xb = torch.from_numpy(x[i : i + 4]).to(device)
            rec, z = encode_decode(vae, xb)
            zs.append(z.cpu().numpy())
            recs.append(rec.cpu().numpy())
    z = np.concatenate(zs, 0)
    rec = np.concatenate(recs, 0)
    n, c, hz, wz = z.shape
    Z = z.transpose(0, 2, 3, 1).reshape(-1, c)
    vis_p, tir_p = patch_means(x, hz, wz)
    vis_f, tir_f = vis_p.reshape(-1), tir_p.reshape(-1)

    scaler = StandardScaler()
    Zs = scaler.fit_transform(Z)
    rng = np.random.default_rng(0)
    idx = rng.choice(len(Z), size=min(80000, len(Z)), replace=False)
    gmm = GaussianMixture(n_components=2, covariance_type="full", random_state=0, n_init=4)
    gmm.fit(Zs[idx])
    hard = gmm.predict(Zs)
    means = [(float(vis_f[hard == k].mean()), float(tir_f[hard == k].mean())) for k in (0, 1)]
    cloud_id = int(np.argmax([v - t for v, t in means]))
    y = (hard == cloud_id).astype(np.int32)
    svm = LinearSVC(C=1.0, class_weight="balanced", max_iter=8000, dual="auto", random_state=0)
    svm.fit(Zs[idx], y[idx])
    w = svm.coef_[0]
    mask = (svm.decision_function(Zs) > 0).reshape(n, hz, wz)

    # Per-channel: Earth vs cloud cell stats (original latent units).
    rows = []
    fig, axes = plt.subplots(1, c, figsize=(3.3 * c, 3.4), constrained_layout=True)
    for ch in range(c):
        earth = Z[y == 0, ch]
        cloud = Z[y == 1, ch]
        d = (cloud.mean() - earth.mean()) / (np.sqrt(0.5 * (earth.var() + cloud.var())) + 1e-9)
        rec_ch = {
            "channel": ch,
            "earth_mean": float(earth.mean()),
            "cloud_mean": float(cloud.mean()),
            "cohens_d": float(d),
            "svm_weight": float(w[ch]),
        }
        rows.append(rec_ch)
        axes[ch].hist(earth, bins=50, density=True, alpha=0.55, color="#4c4c4c", label="Earth cells")
        axes[ch].hist(cloud, bins=50, density=True, alpha=0.55, color="#d62728", label="Cloud cells")
        axes[ch].set_title(f"latent ch{ch}\nCohen d={d:+.2f}  w={w[ch]:+.2f}", fontsize=9)
        axes[ch].legend(fontsize=8)
    fig.suptitle("Each VAE map still mixes Earth and cloud. The 4-vector together is what separates them.")
    fig.savefig(OUT / "each_channel_earth_vs_cloud.png", dpi=140)
    plt.close(fig)

    want = []
    for key in SHOW[:4]:
        for i, name in enumerate(names):
            if key in name:
                want.append(i)
                break

    with torch.no_grad():
        for i in want:
            zi = z[i]
            m = mask[i]
            vis_in = to_vis(x[i])
            # Row 0: input, full decode, cloud mask
            # Row 1: each channel map
            # Row 2: decode ONLY that channel, ONLY cloud cells
            # Row 3: decode ONLY that channel, ONLY earth cells
            fig, axes = plt.subplots(3, c + 1, figsize=(3.0 * (c + 1), 8.6), constrained_layout=True)
            axes[0, 0].imshow(vis_in, cmap="gray", vmin=0, vmax=1, origin="upper")
            axes[0, 0].set_title("input VIS", fontsize=8)
            axes[1, 0].imshow(to_vis(rec[i]), cmap="gray", vmin=0, vmax=1, origin="upper")
            axes[1, 0].set_title("full decode", fontsize=8)
            axes[2, 0].imshow(np.kron(m.astype(float), np.ones((8, 8))), cmap="gray", vmin=0, vmax=1, origin="upper")
            axes[2, 0].set_title("cloud cells", fontsize=8)
            for ax in axes[:, 0]:
                ax.axis("off")

            vmax = np.percentile(np.abs(zi), 99)
            for ch in range(c):
                axes[0, ch + 1].imshow(zi[ch], cmap="coolwarm", vmin=-vmax, vmax=vmax, origin="upper")
                axes[0, ch + 1].set_title(f"ch{ch} map", fontsize=8)
                axes[0, ch + 1].axis("off")

                z_cloud = np.zeros_like(zi)
                z_earth = np.zeros_like(zi)
                z_cloud[ch] = zi[ch] * m
                z_earth[ch] = zi[ch] * (~m)
                img_c = vae.decode(torch.from_numpy(z_cloud[None]).to(device)).sample[0].cpu().numpy()
                img_e = vae.decode(torch.from_numpy(z_earth[None]).to(device)).sample[0].cpu().numpy()
                axes[1, ch + 1].imshow(to_vis(img_c), cmap="gray", vmin=0, vmax=1, origin="upper")
                axes[1, ch + 1].set_title(f"ch{ch} × cloud cells", fontsize=8)
                axes[1, ch + 1].axis("off")
                axes[2, ch + 1].imshow(to_vis(img_e), cmap="gray", vmin=0, vmax=1, origin="upper")
                axes[2, ch + 1].set_title(f"ch{ch} × Earth cells", fontsize=8)
                axes[2, ch + 1].axis("off")
            fig.suptitle(names[i] + "\nCloud is a SET of latent cells, not one whole channel")
            fig.savefig(OUT / f"{names[i]}_channel_vs_cloud.png", dpi=130)
            plt.close(fig)
            print(names[i], flush=True)

    info = {
        "answer": (
            "We can distinguish cloud latents from Earth latents as a hyperplane on the 4-vector "
            "(or RBF of it). We cannot assign one entire VAE channel as 'the cloud latent' — "
            "each of the 4 maps still has both Earth and cloud cells."
        ),
        "per_channel": rows,
        "svm_weights": w.tolist(),
        "output": str(OUT),
    }
    (OUT / "SUMMARY.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    lines = [
        "# Cloud latent vs each VAE channel",
        "",
        "Cloud is **not** one of the 4 maps. It is a **subset of cells** in the 4-D latent.",
        "Each channel still mixes Earth and cloud; the 4 numbers together (then high-D RBF) make the cut.",
        "",
        "| Channel | Earth mean | Cloud mean | Cohen's d | SVM weight |",
        "|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| ch{r['channel']} | {r['earth_mean']:+.3f} | {r['cloud_mean']:+.3f} | "
            f"{r['cohens_d']:+.2f} | {r['svm_weight']:+.3f} |"
        )
    lines += [
        "",
        "Larger |Cohen's d| = that map differs more between Earth cells and cloud cells.",
        f"Output: `{OUT}`",
    ]
    (OUT / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print((OUT / "SUMMARY.md").read_text(encoding="utf-8"), flush=True)


if __name__ == "__main__":
    main()
