"""Extract the user-marked geographic patch from original INSAT HDF5 files.

The screenshot supplies approximate geographic bounds only. No screenshot or
whiteboard pixels enter the saved satellite arrays. This is data preparation,
not a trained cloud mask or a trained Earth/cloud model.
"""
from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.path import Path as PolygonPath
import numpy as np

ROOT = Path(__file__).resolve().parent
RAW = Path(r"D:\cloud\data\raw\3RIMG_L1C_ASIA_MER\3RIMG_L1C_ASIA_MER\2026")
SOURCE = RAW / "OCT" / "05OCT"
OUT = ROOT / "reference"
CHANNELS = ("IMG_TIR1", "IMG_TIR2", "IMG_MIR", "IMG_WV", "IMG_VIS", "IMG_SWIR")

# Manually read city-dot positions in the supplied 863 x 907 screenshot.
# These landmarks estimate geography; they are never model inputs.
LANDMARKS = [
    ("Raipur", 496, 490, 81.6296, 21.2514),
    ("Hyderabad", 417, 591, 78.4867, 17.3850),
    ("Kolkata", 660, 454, 88.3639, 22.5726),
    ("Mumbai", 281, 547, 72.8777, 19.0760),
    ("Prayagraj", 500, 377, 81.8463, 25.4358),
    ("New Delhi", 387, 290, 77.2090, 28.6139),
    ("Jaipur", 353, 337, 75.7873, 26.9124),
]
RED_CORNERS = np.array([[443, 440], [556, 437], [558, 509], [446, 512]], float)
# Keep reference pixels conservatively inside the hand-drawn boundary.
INNER_CORNERS = np.array([[447, 444], [552, 441], [554, 505], [450, 508]], float)


def as_json(value):
    if isinstance(value, bytes):
        return value.decode()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def estimate_region():
    a = np.array([x[1:] for x in LANDMARKS], float)
    merc = np.rad2deg(np.log(np.tan(np.pi / 4 + np.deg2rad(a[:, 3]) / 2)))
    design = np.column_stack((a[:, 2], merc, np.ones(len(a))))
    fit = np.linalg.lstsq(design, a[:, :2], rcond=None)[0]
    residual = np.sqrt(np.sum((design @ fit - a[:, :2]) ** 2, axis=1))

    def inverse(corners):
        xy = np.linalg.solve(fit[:2].T, (corners - fit[2]).T).T
        xy[:, 1] = np.rad2deg(2 * np.arctan(np.exp(np.deg2rad(xy[:, 1]))) - np.pi / 2)
        return xy

    return fit, inverse(RED_CORNERS), inverse(INNER_CORNERS), residual


def coordinates(f):
    p = f["Projection_Information"].attrs
    scalar = lambda name: float(np.asarray(p[name]).squeeze())
    if bytes(p["grid_mapping_name"]).decode() != "mercator":
        raise ValueError("Expected the INSAT ellipsoidal Mercator grid")
    a, b = scalar("semi_major_axis"), scalar("semi_minor_axis")
    e = np.sqrt(1 - (b / a) ** 2)
    ts = np.deg2rad(scalar("standard_parallel"))
    k0 = np.cos(ts) / np.sqrt(1 - e * e * np.sin(ts) ** 2)
    xx, yy = f["X"][...], f["Y"][...]
    assert np.all(np.diff(xx) > 0) and np.all(np.diff(yy) < 0)
    lon = scalar("longitude_of_projection_origin") + np.rad2deg((xx - scalar("false_easting")) / (a * k0))
    t = np.exp(-(yy - scalar("false_northing")) / (a * k0))
    phi = np.pi / 2 - 2 * np.arctan(t)
    for _ in range(12):
        phi = np.pi / 2 - 2 * np.arctan(t * ((1 - e * np.sin(phi)) / (1 + e * np.sin(phi))) ** (e / 2))
    lat = np.rad2deg(phi)
    # Independent file-provided corner checks guard projection/axis mistakes.
    assert abs(lon[0] - float(f.attrs["left_longitude"][0])) < 1e-6
    assert abs(lon[-1] - float(f.attrs["right_longitude"][0])) < 1e-6
    assert abs(lat[0] - float(f.attrs["upper_latitude"][0])) < 1e-6
    assert abs(lat[-1] - float(f.attrs["lower_latitude"][0])) < 1e-6
    return lon, lat


def calibrated(f, channel, lookup, rows, cols):
    raw = f[channel][0, rows, cols].astype(np.int64)
    lut = np.asarray(f[lookup][...]).squeeze().astype(np.float32)
    good = (raw != int(np.asarray(f[channel].attrs["_FillValue"]).squeeze())) & (raw >= 0) & (raw < len(lut))
    values = lut[np.clip(raw, 0, len(lut) - 1)]
    good &= np.isfinite(values)
    if "_FillValue" in f[lookup].attrs:
        good &= values != float(np.asarray(f[lookup].attrs["_FillValue"]).squeeze())
    return np.where(good, values, np.nan).astype(np.float32)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fit, boundary, inner, errors = estimate_region()
    files = sorted(SOURCE.glob("*.h5"))
    if not files:
        raise FileNotFoundError(SOURCE)
    with h5py.File(files[0], "r") as f:
        lon_all, lat_all = coordinates(f)
    lon_sel = np.flatnonzero((lon_all >= inner[:, 0].min()) & (lon_all <= inner[:, 0].max()))
    lat_sel = np.flatnonzero((lat_all >= inner[:, 1].min()) & (lat_all <= inner[:, 1].max()))
    rows = slice(int(lat_sel[0]), int(lat_sel[-1]) + 1)
    cols = slice(int(lon_sel[0]), int(lon_sel[-1]) + 1)
    lon, lat = lon_all[cols], lat_all[rows]
    lg, la = np.meshgrid(lon, lat)
    merc = np.rad2deg(np.log(np.tan(np.pi / 4 + np.deg2rad(la) / 2)))
    screen = np.column_stack((lg.ravel(), merc.ravel(), np.ones(lg.size))) @ fit
    roi = PolygonPath(INNER_CORNERS).contains_points(screen).reshape(lg.shape)
    assert roi.any() and rows.start < rows.stop and cols.start < cols.stop
    records, data = [], []
    for path in files:
        time_utc = datetime.strptime(path.name.split("_")[1] + path.name.split("_")[2], "%d%b%Y%H%M").replace(tzinfo=timezone.utc)
        with h5py.File(path, "r") as f:
            flon, flat = coordinates(f)
            assert np.allclose(flon, lon_all, atol=1e-9) and np.allclose(flat, lat_all, atol=1e-9)
            arrays = {"roi_mask": roi, "latitude": lat, "longitude": lon}
            for channel in CHANNELS:
                assert f[channel].shape[-2:] == (len(lat_all), len(lon_all))
                for suffix in ("TEMP", "RADIANCE", "ALBEDO"):
                    key = channel + "_" + suffix
                    if key in f:
                        arrays[key] = np.where(roi, calibrated(f, channel, key, rows, cols), np.nan)
            ds = f["Sun_Elevation"]
            sun_raw = ds[0, rows, cols]
            sun = sun_raw.astype(np.float32) * float(ds.attrs["scale_factor"][0]) + float(ds.attrs["add_offset"][0])
            sun = np.where((sun_raw != ds.attrs["_FillValue"][0]) & roi, sun, np.nan)
            arrays["sun_elevation_degrees"] = sun
            arrays["source_filename"] = np.array(path.name)
            arrays["time_utc"] = np.array(time_utc.isoformat())
            # Deliberately no 'clear mask': these are unlabelled reference candidates.
            output = OUT / (time_utc.strftime("%Y%m%dT%H%M") + ".npz")
            np.savez_compressed(output, **arrays)
            tir = arrays["IMG_TIR1_TEMP"][roi]
            vis = arrays["IMG_VIS_ALBEDO"][roi]
            valid_tir = np.isfinite(tir) & (tir > 100) & (tir < 400)
            rec = {"source": str(path), "output": output.name,
                   "time_utc": time_utc.isoformat(), "time_ist": time_utc.astimezone(timezone(timedelta(hours=5, minutes=30))).isoformat(),
                   "acquisition_start_utc": as_json(f.attrs["Acquisition_Start_Time"]),
                   "acquisition_end_utc": as_json(f.attrs["Acquisition_End_Time"]),
                   "tir1_valid_fraction": float(valid_tir.mean()),
                   "tir1_min_K": float(np.nanmin(tir)), "tir1_p05_K": float(np.nanpercentile(tir, 5)),
                   "tir1_median_K": float(np.nanmedian(tir)), "tir1_p95_K": float(np.nanpercentile(tir, 95)),
                   "tir1_fraction_below_280K": float(np.mean(tir[valid_tir] < 280)),
                   "vis_albedo_median_pct": float(np.nanmedian(vis)) if np.isfinite(vis).any() else None,
                   "vis_albedo_p95_pct": float(np.nanpercentile(vis, 95)) if np.isfinite(vis).any() else None,
                   "sun_elevation_median_deg": float(np.nanmedian(sun)),
                   "output_sha256": hashlib.sha256(output.read_bytes()).hexdigest()}
        records.append(rec)
        data.append(arrays)
        print(f"{output.name}: TIR1 {rec['tir1_median_K']:.2f} K; sun {rec['sun_elevation_median_deg']:.1f} deg", flush=True)

    with (OUT / "inventory.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    report = {
        "purpose": "Raw INSAT reference candidates from the geographic region marked by the user",
        "source_directory": str(SOURCE), "reference_status": "Candidates; cloud screening and visual review required",
        "screenshot_used_as_training_pixels": False,
        "geolocation_method": "Approximate affine fit of screenshot city landmarks in spherical Mercator, then native INSAT ellipsoidal Mercator coordinates",
        "landmarks": LANDMARKS, "landmark_residuals_pixels": errors.tolist(),
        "boundary_lon_lat_approx": boundary.tolist(), "inner_boundary_lon_lat_approx": inner.tolist(),
        "geographic_precision_note": "Hand-drawn screenshot bounds are approximate; a four-screen-pixel interior margin is used. Native satellite coordinates are exact to the file metadata.",
        "row_slice_start_stop": [rows.start, rows.stop], "column_slice_start_stop": [cols.start, cols.stop],
        "shape_rows_columns": list(roi.shape), "roi_pixels": int(roi.sum()),
        "bounds_of_saved_pixel_centres": {"west": float(lon.min()), "east": float(lon.max()), "south": float(lat.min()), "north": float(lat.max())},
        "nominal_grid_resolution_km": 4,
        "october_files": len(files),
        "july_september_source_files": {month: len(list((RAW / month).rglob("*.h5"))) for month in ("JUL", "AUG", "SEP")},
        "units": {"TEMP": "Kelvin brightness temperature, not retrieved land surface temperature", "RADIANCE": "mW cm^-2 sr^-1 micrometre^-1", "ALBEDO": "percent from in-file LUT"},
        "time_note": "Screenshot 09:45 is assumed IST only for choosing the 04:15 UTC inspection example. Frame scan start/end are preserved; screenshots use another satellite and are not exact simultaneous ground truth.",
        "cloud_screening_note": "Cold tails and visible brightness are diagnostics, not an official cloud mask. A warm pixel does not prove absence of low cloud or thin cirrus.",
        "records": records,
    }
    (OUT / "manifest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    daylight = [i for i, r in enumerate(records) if r["sun_elevation_median_deg"] > 20]
    chosen = daylight[::max(1, len(daylight) // 8)][:8]
    fig, axes = plt.subplots(2, len(chosen), figsize=(2.3 * len(chosen), 5), squeeze=False)
    for col, idx in enumerate(chosen):
        for row, (key, lo, hi, cmap) in enumerate((("IMG_VIS_ALBEDO", 0, 60, "gray"), ("IMG_TIR1_TEMP", 260, 315, "gray_r"))):
            axes[row, col].imshow(data[idx][key], vmin=lo, vmax=hi, cmap=cmap, interpolation="nearest")
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
        axes[0, col].set_title(records[idx]["time_ist"][11:16] + " IST", fontsize=11)
    axes[0, 0].set_ylabel("VIS albedo\n0 to 60%")
    axes[1, 0].set_ylabel("TIR1 brightness\n315 K dark / 260 K white")
    fig.suptitle("Raw INSAT-3DR: only the interior of the marked geographic region | 5 October 2026\nCloud status must be checked at each time", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT / "daylight_candidates.png", dpi=130)
    plt.close(fig)

    preferred = next(i for i, p in enumerate(files) if "_0415_" in p.name)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.5))
    extent = (lon[0], lon[-1], lat[-1], lat[0])
    for ax, (key, cmap, lo, hi, title) in zip(axes, (("IMG_VIS_ALBEDO", "gray", 0, 60, "Visible albedo (%)"), ("IMG_TIR1_TEMP", "gray_r", 275, 315, "TIR1 brightness temperature (K)"), ("IMG_TIR2_TEMP", "gray_r", 275, 315, "TIR2 brightness temperature (K)"))):
        img = ax.pcolormesh(lon, lat, data[preferred][key], shading="nearest", rasterized=True, cmap=cmap, vmin=lo, vmax=hi)
        ax.scatter([81.6296], [21.2514], marker="+", color="#e34a33", s=50)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Longitude (E)")
        fig.colorbar(img, ax=ax, shrink=0.65)
    axes[0].set_ylabel("Latitude (N)")
    fig.suptitle("Reference candidate from raw HDF5 | 5 Oct 2026, 04:15 UTC / 09:45 IST nominal\nApproximate red-box geography; + marks Raipur. No screenshot pixels used.", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "reference_0945_IST.png", dpi=140)
    plt.close(fig)
    print(json.dumps({k: report[k] for k in ("shape_rows_columns", "roi_pixels", "bounds_of_saved_pixel_centres", "october_files", "july_september_source_files")}, indent=2))


if __name__ == "__main__":
    main()
