"""Decode cloud latents only and compare to the actual satellite stamp.

Keep only hyperplane cloud-side cells in the VAE latent, pass through the
decoder, put that next to the real VIS (and TIR) image.

Run from D:\\cloud:
  python -u experiments/cloud_only_decode_compare.py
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
from cloud_vae_latent_split import patch_means

OUT = Path(r"D:\cloud\results\cloud_only_decode_compare_aug2026")
SHOW = (
    "05AUG2026_0400",
    "05AUG2026_0600",
    "05AUG2026_0800",
    "18AUG2026_0400",
    "18AUG2026_0600",
    "18AUG2026_0800",
    "31AUG2026_0400",
    "31AUG2026_0600",
    "31AUG2026_0800",
)


def to_tir(rgb_m11):
    return np.clip((rgb_m11[1] + 1.0) * 0.5, 0, 1)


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
    mask = (svm.decision_function(Zs) > 0).reshape(n, hz, wz)

    want = []
    for key in SHOW:
        for i, name in enumerate(names):
            if key in name:
                want.append(i)
                break
    if len(want) < 6:
        want = list(range(min(9, len(names))))

    rows = []
    k = len(want)
    sheet, saxes = plt.subplots(k, 3, figsize=(10.2, 3.15 * k), constrained_layout=True)
    if k == 1:
        saxes = np.array([saxes])

    with torch.no_grad():
        for row, i in enumerate(want):
            zi = z[i]
            m = mask[i]
            z_c = torch.from_numpy((zi * m[None])[None]).to(device)
            cloud = vae.decode(z_c).sample[0].cpu().numpy()
            vis_act = to_vis(x[i])
            tir_act = to_tir(x[i])
            vis_cloud = to_vis(cloud)
            tir_cloud = to_tir(cloud)

            fig, axes = plt.subplots(2, 2, figsize=(8.4, 8.2), constrained_layout=True)
            axes[0, 0].imshow(vis_act, cmap="gray", vmin=0, vmax=1, origin="upper")
            axes[0, 0].set_title("ACTUAL satellite VIS")
            axes[0, 1].imshow(vis_cloud, cmap="gray", vmin=0, vmax=1, origin="upper")
            axes[0, 1].set_title("DECODER: cloud latents only (VIS)")
            axes[1, 0].imshow(tir_act, cmap="gray_r", vmin=0, vmax=1, origin="upper")
            axes[1, 0].set_title("ACTUAL satellite TIR1")
            axes[1, 1].imshow(tir_cloud, cmap="gray_r", vmin=0, vmax=1, origin="upper")
            axes[1, 1].set_title("DECODER: cloud latents only (TIR)")
            for ax in axes.ravel():
                ax.axis("off")
            fig.suptitle(names[i] + f"  |  cloud cells {100*m.mean():.0f}% of latent")
            png = OUT / f"{names[i]}_actual_vs_cloud_decode.png"
            fig.savefig(png, dpi=140)
            plt.close(fig)

            saxes[row, 0].imshow(vis_act, cmap="gray", vmin=0, vmax=1, origin="upper")
            saxes[row, 1].imshow(vis_cloud, cmap="gray", vmin=0, vmax=1, origin="upper")
            saxes[row, 2].imshow(np.kron(m.astype(float), np.ones((8, 8))), cmap="gray", vmin=0, vmax=1, origin="upper")
            saxes[row, 0].set_ylabel(names[i][6:18], fontsize=8)
            for ax in saxes[row]:
                ax.set_xticks([])
                ax.set_yticks([])
            if row == 0:
                saxes[row, 0].set_title("ACTUAL VIS")
                saxes[row, 1].set_title("cloud-latent decode")
                saxes[row, 2].set_title("cloud cells kept")

            np.savez_compressed(
                png.with_suffix(".npz"),
                vis_actual=vis_act.astype(np.float32),
                tir_actual=tir_act.astype(np.float32),
                vis_cloud_decode=vis_cloud.astype(np.float32),
                tir_cloud_decode=tir_cloud.astype(np.float32),
                cloud_mask=m.astype(np.uint8),
            )
            rec = {
                "name": names[i],
                "png": str(png),
                "cloud_cell_frac": float(m.mean()),
                "vis_mse_actual_vs_cloud_decode": float(np.mean((vis_act - vis_cloud) ** 2)),
                "vis_corr": float(np.corrcoef(vis_act.ravel(), vis_cloud.ravel())[0, 1]),
            }
            rows.append(rec)
            print(json.dumps(rec, indent=2), flush=True)

    sheet.suptitle("Actual satellite VIS  |  decoder(cloud latents only)  |  which latent cells were kept")
    sheet.savefig(OUT / "contact_sheet_actual_vs_cloud_decode.png", dpi=130)
    plt.close(sheet)

    summary = {
        "idea": "Zero Earth-side latent cells, decode the rest, compare to the real satellite stamp.",
        "examples": rows,
        "output": str(OUT),
    }
    (OUT / "SUMMARY.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lines = [
        "# Actual satellite vs decoder(cloud latents only)",
        "",
        "Left: real VIS. Right: only cloud-side VAE cells passed through the decoder.",
        "",
        "| Stamp | Cloud cells | VIS corr vs actual | Panel |",
        "|---|---:|---:|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['name']} | {100*r['cloud_cell_frac']:.0f}% | {r['vis_corr']:.3f} | `{Path(r['png']).name}` |"
        )
    lines += ["", f"Contact sheet: `{OUT / 'contact_sheet_actual_vs_cloud_decode.png'}`"]
    (OUT / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print((OUT / "SUMMARY.md").read_text(encoding="utf-8"), flush=True)


if __name__ == "__main__":
    main()
