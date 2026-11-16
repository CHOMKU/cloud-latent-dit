"""Refresh geographic reference plots without modifying frozen numerical inputs."""
import json
from pathlib import Path

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import numpy as np

from extract_reference import coordinates
from earthcloud.diagnostics import geographic_mesh


def main():
    root = Path(__file__).resolve().parent/'reference'
    manifest = json.loads((root/'manifest.json').read_text())
    selection = json.loads((root/'selected_reference.json').read_text())
    with np.load(root/'screened_reference.npz', allow_pickle=False) as f:
        arrays = {k: f[k] for k in f.files}
    with h5py.File(selection['source'], 'r') as f:
        lon, lat = coordinates(f)
        rr = np.flatnonzero((lat >= 6) & (lat <= 38))
        cc = np.flatnonzero((lon >= 67) & (lon <= 99))
        counts = f['IMG_VIS'][0, rr[0]:rr[-1]+1, cc[0]:cc[-1]+1].astype(int)
        lut = f['IMG_VIS_ALBEDO'][...].squeeze()
        valid = (counts >= 0) & (counts < len(lut)) & (counts != np.asarray(f['IMG_VIS'].attrs['_FillValue']).item())
        image = np.where(valid, lut[np.clip(counts, 0, len(lut)-1)], np.nan)
    fig, ax = plt.subplots(figsize=(8, 9))
    geographic_mesh(ax, lon[cc], lat[rr], image, cmap='gray', vmin=0, vmax=60)
    ax.add_patch(Polygon(manifest['boundary_lon_lat_approx'], closed=True, fill=False, edgecolor='#ff5149', linewidth=2))
    ax.add_patch(Polygon(manifest['inner_boundary_lon_lat_approx'], closed=True, fill=False, edgecolor='#ffda6a', linewidth=1.3, linestyle='--'))
    for name, _, _, citylon, citylat in manifest['landmarks']:
        ax.plot(citylon, citylat, '.', color='white', markersize=3)
        ax.text(citylon+.25, citylat, name, color='white', fontsize=8)
    ax.set(xlabel='Longitude (E)', ylabel='Latitude (N)', title='Raw INSAT-3DR visible data | 5 Oct 2026, 09:45 IST nominal\nRed: estimated marked area. Yellow: extraction interior.')
    fig.tight_layout()
    fig.savefig(root/'raw_india_region.png', dpi=130)
    fig.savefig(root/'raw_india_region.jpg', dpi=100)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    mask, roi = arrays['screened_clear_candidate_mask'], arrays['roi_mask']
    geographic_mesh(ax, arrays['longitude'], arrays['latitude'], mask.astype(float), cmap='Greens', vmin=0, vmax=1)
    ax.set(title=f'Screened reference support: {int(mask.sum()):,} of {int(roi.sum()):,} ROI pixels\nHeuristic weak label; no independent cloud-mask validation', xlabel='Longitude (E)', ylabel='Latitude (N)')
    fig.tight_layout()
    fig.savefig(root/'screened_reference_mask.png', dpi=130)
    plt.close(fig)
    print('Geographic reference previews refreshed; numerical reference unchanged.')


if __name__ == '__main__':
    main()
