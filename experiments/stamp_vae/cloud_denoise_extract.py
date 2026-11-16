"""August HDF -> VIS/TIR images + denoise + significant-cloud extraction.

Daytime 3SIMG experiment around Kantabanji:
  1) Convert HDF counts via LUT to VIS albedo (%) and TIR1 brightness temp (K)
  2) Crop a site-centred window
  3) Denoise (median + bilateral)
  4) Extract significant clouds (VIS bright and/or TIR cold) with morphology
  5) Save before/after panels under results/cloud_denoise_aug2026/

Run from D:\\cloud:
  python -u experiments/cloud_denoise_extract.py
  python -u experiments/cloud_denoise_extract.py --limit 6
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import cv2
import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW_3SIMG = ROOT / "data/raw/3SIMG_L1C_ASIA_MER/3SIMG_L1C_ASIA_MER/2026/AUG"
OUT = ROOT / "results/cloud_denoise_aug2026"
SITE = json.loads((ROOT / "sites/kantabanji.json").read_text())["center"]


def parse_name_time(name: str) -> datetime:
    # 3SIMG_05AUG2026_0400_L1C_...
    parts = name.split("_")
    return datetime.strptime(parts[1] + parts[2], "%d%b%Y%H%M")


def apply_lut(counts: np.ndarray, lut: np.ndarray, fill: int) -> np.ndarray:
    c = np.asarray(counts, dtype=np.int32)
    out = np.full(c.shape, np.nan, dtype=np.float32)
    ok = (c >= 0) & (c < len(lut)) & (c != fill)
    out[ok] = lut[c[ok]].astype(np.float32)
    # Some LUTs use 0 / sentinel for invalid calibrated values.
    bad = ~np.isfinite(out)
    out[bad] = np.nan
    return out


def site_crop_indices(f, extent_km: float = 400.0, pixels: int = 256):
    """Site-centred Mercator crop indices (same idea as cloudcast_v2)."""
    p = f["Projection_Information"].attrs
    scalar = lambda k: float(np.asarray(p[k]).squeeze())
    a, b = scalar("semi_major_axis"), scalar("semi_minor_axis")
    e2 = 1 - (b / a) ** 2
    e = np.sqrt(e2)
    phi, ts = np.radians([SITE["lat"], scalar("standard_parallel")])
    k0 = np.cos(ts) / np.sqrt(1 - e2 * np.sin(ts) ** 2)
    scale = k0 * np.sqrt(1 - e2 * np.sin(phi) ** 2) / np.cos(phi)
    x = a * k0 * np.radians(SITE["lon"] - scalar("longitude_of_projection_origin")) + scalar("false_easting")
    y = (
        a * k0 * np.log(np.tan(np.pi / 4 + phi / 2) * ((1 - e * np.sin(phi)) / (1 + e * np.sin(phi))) ** (e / 2))
        + scalar("false_northing")
    )
    X, Y = f["X"][...], f["Y"][...]
    offset = ((np.arange(pixels) + 0.5) / pixels - 0.5) * extent_km * 1000 * scale
    gx, gy = x + offset, y - offset
    cols = np.interp(gx, X, np.arange(len(X)))
    rows = np.interp(gy, Y[::-1], np.arange(len(Y))[::-1])
    return rows.astype("float32"), cols.astype("float32")


def resample(field: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    rr, cc = np.meshgrid(rows, cols, indexing="ij")
    return cv2.remap(
        field.astype(np.float32),
        cc.astype(np.float32),
        rr.astype(np.float32),
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=np.nan,
    )


def denoise_float(field: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Median then bilateral on a filled float field; restore invalids."""
    x = field.copy()
    fill = float(np.nanmedian(x[valid])) if valid.any() else 0.0
    x[~valid] = fill
    # OpenCV bilateral wants 8-bit or float32 in a limited range; work in float32.
    med = cv2.medianBlur(x.astype(np.float32), 5)
    # Scale to 0-1 for bilateral stability, then unscale.
    lo, hi = np.percentile(med[valid], [1, 99]) if valid.any() else (float(med.min()), float(med.max()))
    hi = max(hi, lo + 1e-3)
    norm = np.clip((med - lo) / (hi - lo), 0, 1).astype(np.float32)
    smooth = cv2.bilateralFilter(norm, d=7, sigmaColor=0.08, sigmaSpace=5)
    out = smooth * (hi - lo) + lo
    out[~valid] = np.nan
    return out.astype(np.float32)


def significant_cloud_mask(
    vis_alb: np.ndarray,
    tir_k: np.ndarray,
    vis_min_albedo: float = 28.0,
    tir_max_k: float = 273.0,
    min_area_px: int = 25,
):
    """Significant clouds: bright VIS and/or cold TIR, after morphological cleanup.

    - speckles removed with opening
    - small components dropped
    - holes filled with closing
    """
    vis_ok = np.isfinite(vis_alb)
    tir_ok = np.isfinite(tir_k)
    # Adaptive assists fixed thresholds so thin haze is less dominant.
    vis_adapt = False
    tir_adapt = False
    if vis_ok.any():
        vis_p = float(np.nanpercentile(vis_alb[vis_ok], 80))
        # Cap so overcast scenes still keep bright decks, not only the brightest 20%.
        vis_thr = float(np.clip(max(vis_min_albedo, vis_p), vis_min_albedo, 45.0))
        vis_adapt = vis_thr > vis_min_albedo
    else:
        vis_thr = vis_min_albedo
    if tir_ok.any():
        tir_p = float(np.nanpercentile(tir_k[tir_ok], 25))
        # Keep cold-cloud cores but do not require tropopause-level BT.
        tir_thr = float(np.clip(min(tir_max_k, tir_p), 245.0, tir_max_k))
        tir_adapt = tir_thr < tir_max_k
    else:
        tir_thr = tir_max_k

    bright = vis_ok & (vis_alb >= vis_thr)
    cold = tir_ok & (tir_k <= tir_thr)
    # Strong cloud: either cold top OR bright VIS; prefer intersection when both exist.
    both = bright & cold
    if both.sum() >= min_area_px:
        raw = both
        mode = "vis_and_tir"
    else:
        raw = bright | cold
        mode = "vis_or_tir"

    u8 = (raw.astype(np.uint8) * 255)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    opened = cv2.morphologyEx(u8, cv2.MORPH_OPEN, kernel, iterations=1)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel, iterations=2)

    n, labels, stats, _ = cv2.connectedComponentsWithStats((closed > 0).astype(np.uint8), connectivity=8)
    cleaned = np.zeros_like(closed)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area_px:
            cleaned[labels == i] = 255

    meta = {
        "vis_threshold_albedo_pct": vis_thr,
        "tir_threshold_K": tir_thr,
        "vis_threshold_raised": vis_adapt,
        "tir_threshold_lowered": tir_adapt,
        "combine_mode": mode,
        "raw_cloud_fraction": float(raw.mean()),
        "clean_cloud_fraction": float((cleaned > 0).mean()),
        "components_kept": int(((stats[1:, cv2.CC_STAT_AREA] >= min_area_px).sum()) if n > 1 else 0),
        "min_area_px": min_area_px,
    }
    return cleaned > 0, meta


def load_crop(path: Path, extent_km: float = 400.0, pixels: int = 256):
    with h5py.File(path, "r") as f:
        rows, cols = site_crop_indices(f, extent_km=extent_km, pixels=pixels)
        vis_counts = f["IMG_VIS"][0]
        tir_counts = f["IMG_TIR1"][0]
        vis_lut = f["IMG_VIS_ALBEDO"][...]
        tir_lut = f["IMG_TIR1_TEMP"][...]
        vis_fill = int(np.asarray(f["IMG_VIS"].attrs["_FillValue"]).squeeze())
        tir_fill = int(np.asarray(f["IMG_TIR1"].attrs["_FillValue"]).squeeze())
        vis = apply_lut(vis_counts, vis_lut, vis_fill)
        tir = apply_lut(tir_counts, tir_lut, tir_fill)
        # Albedo LUT is 0-100; night/fill often 0 — treat very low sun later via selection.
        vis_c = resample(vis, rows, cols)
        tir_c = resample(tir, rows, cols)
    return vis_c, tir_c


def panel(path: Path, vis_raw, tir_raw, vis_dn, tir_dn, mask, meta, extent_km: float):
    half = extent_km / 2
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 8.2), constrained_layout=True)
    extent = [-half, half, -half, half]

    def show(ax, img, title, cmap, vmin, vmax, invert=False):
        data = np.array(img, copy=True)
        if invert:
            # colder / brighter cloud look
            ax.imshow(data, cmap=cmap, vmin=vmin, vmax=vmax, origin="upper", extent=extent)
        else:
            ax.imshow(data, cmap=cmap, vmin=vmin, vmax=vmax, origin="upper", extent=extent)
        ax.plot(0, 0, "+", color="tomato", markersize=10)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("East km")
        ax.set_ylabel("North km")

    show(axes[0, 0], vis_raw, "VIS albedo raw (%)", "gray", 0, 80)
    show(axes[0, 1], vis_dn, "VIS denoised", "gray", 0, 80)
    axes[0, 2].imshow(mask, cmap="gray", vmin=0, vmax=1, origin="upper", extent=extent)
    axes[0, 2].plot(0, 0, "+", color="tomato", markersize=10)
    axes[0, 2].set_title(f"Significant cloud mask\n{meta['combine_mode']}  frac={meta['clean_cloud_fraction']:.2f}")
    axes[0, 2].set_xlabel("East km")

    show(axes[1, 0], tir_raw, "TIR1 BT raw (K)", "gray_r", 200, 300)
    show(axes[1, 1], tir_dn, "TIR1 denoised (K)", "gray_r", 200, 300)

    # Overlay: denoised VIS with red cloud contour
    axes[1, 2].imshow(vis_dn, cmap="gray", vmin=0, vmax=80, origin="upper", extent=extent)
    if mask.any():
        axes[1, 2].contour(np.linspace(-half, half, mask.shape[1]),
                           np.linspace(half, -half, mask.shape[0]),
                           mask.astype(float), levels=[0.5], colors="red", linewidths=0.8)
    axes[1, 2].plot(0, 0, "+", color="cyan", markersize=10)
    axes[1, 2].set_title("Denoised VIS + cloud outline")
    axes[1, 2].set_xlabel("East km")

    fig.suptitle(
        f"{path.name}\nVIS thr={meta['vis_threshold_albedo_pct']:.1f}%  "
        f"TIR thr={meta['tir_threshold_K']:.1f}K  kept components={meta['components_kept']}",
        fontsize=11,
    )
    out = OUT / f"{path.stem}_cloud_clean.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


def pick_files(limit: int):
    files = sorted(RAW_3SIMG.rglob("3SIMG_*_L1C_ASIA_MER_V01R00.h5"))
    daytime = []
    for p in files:
        t = parse_name_time(p.name)
        # Solar hours near site roughly 00:30–12:30 UTC; prefer mid-morning/afternoon.
        if 3 <= t.hour <= 9:
            daytime.append(p)
    if not daytime:
        daytime = files
    # Spread across August: take evenly spaced.
    if len(daytime) <= limit:
        return daytime
    idx = np.linspace(0, len(daytime) - 1, limit).astype(int)
    return [daytime[i] for i in idx]


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--limit", type=int, default=8)
    ap.add_argument("--extent-km", type=float, default=400.0)
    ap.add_argument("--pixels", type=int, default=256)
    ap.add_argument("--vis-min", type=float, default=28.0, help="Minimum VIS albedo %% for cloud")
    ap.add_argument("--tir-max", type=float, default=273.0, help="Maximum TIR1 K for cold cloud")
    ap.add_argument("--min-area", type=int, default=25)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    files = pick_files(args.limit)
    rows = []
    print(json.dumps({"n_files": len(files), "out": str(OUT)}, indent=2), flush=True)

    for p in files:
        print(f"Processing {p.name} ...", flush=True)
        try:
            vis, tir = load_crop(p, extent_km=args.extent_km, pixels=args.pixels)
        except (OSError, KeyError, ValueError) as err:
            print(f"  skip unreadable {p.name}: {err}", flush=True)
            continue
        vis_ok = np.isfinite(vis)
        tir_ok = np.isfinite(tir)
        # Skip nearly-dark VIS frames (night / bad illumination).
        if vis_ok.mean() < 0.5 or float(np.nanmedian(vis)) < 5:
            print(f"  skip low-VIS {p.name}", flush=True)
            continue
        vis_dn = denoise_float(vis, vis_ok)
        tir_dn = denoise_float(tir, tir_ok)
        mask, meta = significant_cloud_mask(
            vis_dn,
            tir_dn,
            vis_min_albedo=args.vis_min,
            tir_max_k=args.tir_max,
            min_area_px=args.min_area,
        )
        png = panel(p, vis, tir, vis_dn, tir_dn, mask, meta, args.extent_km)
        # Also save raw arrays for later experiments.
        np.savez_compressed(
            OUT / f"{p.stem}_fields.npz",
            vis_albedo_raw=vis.astype(np.float32),
            tir_bt_raw_K=tir.astype(np.float32),
            vis_albedo_denoised=vis_dn.astype(np.float32),
            tir_bt_denoised_K=tir_dn.astype(np.float32),
            cloud_mask=mask.astype(np.uint8),
            extent_km=np.float32(args.extent_km),
            site_lat=np.float32(SITE["lat"]),
            site_lon=np.float32(SITE["lon"]),
        )
        rec = {
            "file": str(p),
            "png": str(png),
            "time_utc": parse_name_time(p.name).isoformat(),
            **meta,
            "vis_median": float(np.nanmedian(vis)),
            "tir_median_K": float(np.nanmedian(tir)),
        }
        rows.append(rec)
        print(json.dumps({k: rec[k] for k in ["time_utc", "combine_mode", "clean_cloud_fraction", "png"]}, indent=2), flush=True)

    summary = {
        "site": SITE,
        "extent_km": args.extent_km,
        "pixels": args.pixels,
        "n_processed": len(rows),
        "frames": rows,
        "method": {
            "denoise": "medianBlur(5) + bilateralFilter on percentile-normalized field",
            "cloud": "adaptive VIS albedo / TIR cold thresholds + morph open/close + min area",
            "note": "Experimental significant-cloud cleanup for visualization; not a calibrated cloud product.",
        },
    }
    (OUT / "SUMMARY.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lines = [
        "# August 2026 cloud denoise / extract experiment",
        "",
        f"- Site: Kantabanji ({SITE['lat']:.4f}N, {SITE['lon']:.4f}E)",
        f"- Crop: {args.extent_km:.0f} km, {args.pixels} px",
        f"- Frames processed: {len(rows)}",
        "",
        "## Pipeline",
        "1. HDF counts → VIS albedo (%) and TIR1 brightness temperature (K) via product LUTs",
        "2. Site-centred crop",
        "3. Denoise: median + bilateral",
        "4. Significant clouds: bright VIS and/or cold TIR, morphology to drop speckles",
        "",
        "| Time UTC | Mode | Cloud frac | Panel |",
        "|---|---|---:|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['time_utc']} | {r['combine_mode']} | {r['clean_cloud_fraction']:.3f} | `{Path(r['png']).name}` |"
        )
    lines += ["", f"Output folder: `{OUT}`"]
    (OUT / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print((OUT / "SUMMARY.md").read_text(encoding="utf-8"), flush=True)


if __name__ == "__main__":
    main()
