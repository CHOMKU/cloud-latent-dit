"""Select a screened reference, verify its provenance, and render review plots."""
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from scipy.ndimage import binary_erosion, median_filter

from extract_reference import ROOT, OUT, coordinates


def main():
    manifest = json.loads((OUT / "manifest.json").read_text())
    selected_name = "20261005T0415.npz"
    record = next(x for x in manifest["records"] if x["output"] == selected_name)
    with np.load(OUT / selected_name, allow_pickle=False) as f:
        arrays = {k: f[k].copy() for k in f.files}
    roi = arrays["roi_mask"]
    thermal = arrays["IMG_TIR1_TEMP"]
    vis = arrays["IMG_VIS_ALBEDO"]
    local = median_filter(np.where(roi, thermal, np.nanmedian(thermal)), size=7)
    valid = roi & np.isfinite(thermal) & np.isfinite(arrays["IMG_TIR2_TEMP"]) & np.isfinite(vis)
    screened = valid & (arrays["sun_elevation_degrees"] > 20) & (thermal > 290) & (vis < 25) & (thermal >= local - 2)
    screened = binary_erosion(screened, iterations=1)
    arrays["screened_clear_candidate_mask"] = screened
    arrays["reference_label_status"] = np.array("Heuristic weak label; not an official cloud mask or independently validated cloud-free ground truth")
    np.savez_compressed(OUT / "screened_reference.npz", **arrays)
    assert screened.sum() > 0 and np.all(~screened | roi)

    # Independently compare every saved radiometric channel with its source LUT.
    verified_arrays = 0
    r0, r1 = manifest["row_slice_start_stop"]
    c0, c1 = manifest["column_slice_start_stop"]
    for rec in manifest["records"]:
        output = OUT / rec["output"]
        assert hashlib.sha256(output.read_bytes()).hexdigest() == rec["output_sha256"]
        with np.load(output, allow_pickle=False) as saved, h5py.File(rec["source"], "r") as source:
            assert str(saved["source_filename"]) == Path(rec["source"]).name
            assert str(saved["time_utc"]) == rec["time_utc"]
            assert np.array_equal(saved["roi_mask"], roi)
            for key in saved.files:
                if not key.startswith("IMG_"):
                    continue
                channel = key.rsplit("_", 1)[0]
                counts = source[channel][0, r0:r1, c0:c1].astype(int)
                lut = source[key][...].squeeze()
                mask = roi & (counts != int(source[channel].attrs["_FillValue"][0])) & (counts < len(lut))
                expected = lut[np.clip(counts, 0, len(lut) - 1)]
                mask &= np.isfinite(expected)
                if "_FillValue" in source[key].attrs:
                    mask &= expected != source[key].attrs["_FillValue"][0]
                assert np.array_equal(saved[key][mask], expected[mask]), (output, key)
                assert np.isnan(saved[key][~mask]).all(), (output, key, "mask")
                verified_arrays += 1

    with h5py.File(record["source"], "r") as f:
        lon, lat = coordinates(f)
        p = f["Projection_Information"].attrs
        a, b = float(p["semi_major_axis"][0]), float(p["semi_minor_axis"][0])
        e = np.sqrt(1 - (b / a) ** 2)
        ts = np.deg2rad(float(p["standard_parallel"][0]))
        scale = np.cos(ts) / np.sqrt(1 - e * e * np.sin(ts) ** 2)
        ph = np.deg2rad(arrays["latitude"])
        yy = a * scale * np.log(np.tan(np.pi / 4 + ph / 2) * ((1 - e * np.sin(ph)) / (1 + e * np.sin(ph))) ** (e / 2))
        xx = a * scale * np.deg2rad(arrays["longitude"] - float(p["longitude_of_projection_origin"][0]))
        xerr = float(np.max(np.abs(xx - f["X"][c0:c1])))
        yerr = float(np.max(np.abs(yy - f["Y"][r0:r1])))
        assert xerr < 0.001 and yerr < 0.001

        rr = np.flatnonzero((lat >= 6) & (lat <= 38))
        cc = np.flatnonzero((lon >= 67) & (lon <= 99))
        counts = f["IMG_VIS"][0, rr[0]:rr[-1] + 1, cc[0]:cc[-1] + 1]
        image = f["IMG_VIS_ALBEDO"][...].squeeze()[counts]
        fig, ax = plt.subplots(figsize=(8, 9))
        ax.pcolormesh(lon[cc[0]:cc[-1]+1], lat[rr[0]:rr[-1]+1], image, shading="nearest", rasterized=True, cmap="gray", vmin=0, vmax=60)
        ax.add_patch(Polygon(manifest["boundary_lon_lat_approx"], closed=True, fill=False, edgecolor="#ff5149", linewidth=2))
        ax.add_patch(Polygon(manifest["inner_boundary_lon_lat_approx"], closed=True, fill=False, edgecolor="#ffda6a", linewidth=1.3, linestyle="--"))
        for name, _, _, citylon, citylat in manifest["landmarks"]:
            ax.plot(citylon, citylat, ".", color="white", markersize=3)
            ax.text(citylon + .25, citylat, name, color="white", fontsize=8)
        ax.set(xlabel="Longitude (E)", ylabel="Latitude (N)", title="Raw INSAT-3DR visible data | 5 Oct 2026, 09:45 IST nominal\nRed: estimated marked area. Yellow: extraction interior.")
        fig.tight_layout()
        fig.savefig(OUT / "raw_india_region.png", dpi=130)
        fig.savefig(OUT / "raw_india_region.jpg", dpi=100)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.pcolormesh(arrays["longitude"], arrays["latitude"], screened, shading="nearest", rasterized=True, cmap="Greens", vmin=0, vmax=1)
    ax.set(title=f"Screened reference support: {int(screened.sum()):,} of {int(roi.sum()):,} ROI pixels\nHeuristic weak label; no independent cloud-mask validation", xlabel="Longitude (E)", ylabel="Latitude (N)")
    fig.tight_layout()
    fig.savefig(OUT / "screened_reference_mask.png", dpi=130)
    plt.close(fig)

    summary = {
        "status": "PASS: extraction and provenance verified; scientific cloud labels remain heuristic",
        "source_files_checked": len(manifest["records"]),
        "calibrated_arrays_checked_against_source_lut": verified_arrays,
        "projection_roundtrip_error_metres": {"x": xerr, "y": yerr},
        "selected_source": record["source"],
        "selected_source_sha256": hashlib.sha256(Path(record["source"]).read_bytes()).hexdigest(),
        "selected_reference": str(OUT / "screened_reference.npz"),
        "selected_reference_sha256": hashlib.sha256((OUT / "screened_reference.npz").read_bytes()).hexdigest(),
        "selected_time_utc": record["time_utc"], "selected_time_ist": record["time_ist"],
        "shape": list(roi.shape), "roi_pixels": int(roi.sum()), "screened_reference_pixels": int(screened.sum()),
        "screening_criteria": {"finite_TIR1_TIR2_VIS": True, "sun_elevation_min_degrees": 20, "TIR1_min_K": 290, "VIS_albedo_max_pct": 25, "max_cold_departure_from_7x7_median_K": 2, "erosion_pixels": 1},
        "screening_scope": "Conservative reference selection for this location and timestamp only; thresholds are not a validated all-India cloud detector",
        "not_verified": ["Absence of thin cirrus or warm low clouds", "Earth/cloud semantic separation", "Model performance"],
        "model_training_started": False,
    }
    (OUT / "verification.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (OUT / "selected_reference.json").write_text(json.dumps({**record, "selected_array_file": "screened_reference.npz", "training_mask_key": "screened_clear_candidate_mask", "reference_confidence": "heuristic weak label", "screened_pixels": int(screened.sum())}, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
