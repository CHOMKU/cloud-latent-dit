"""Masked feature diagnostics and geographically correct raster plotting."""
from datetime import datetime

import numpy as np
import torch


def masked_latent_statistics(values, support, collapse_threshold=1e-3):
    values = values.detach().float()
    support = support.bool()
    count = support.sum((-2, -1), keepdim=True)
    sample_valid = count[:, 0, 0, 0] > 1
    clean = torch.where(support, values, 0.)
    mean = clean.sum((-2, -1), keepdim=True)/count.clamp_min(1)
    variance = torch.where(support, (values-mean).square(), 0.).sum((-2, -1), keepdim=True)/count.clamp_min(1)
    spatial_std = variance.sqrt()[:, :, 0, 0]
    if not sample_valid.any():
        return {'valid_samples': 0, 'rms': None, 'spatial_std_per_channel': [None]*values.shape[1], 'collapsed_channels': None, 'collapse_fraction_per_channel': [None]*values.shape[1]}
    selected = spatial_std[sample_valid]
    rms = torch.sqrt(clean[sample_valid].square().sum()/(count[sample_valid].sum()*values.shape[1]))
    return {'valid_samples': int(sample_valid.sum()), 'rms': float(rms),
            'spatial_std_per_channel': selected.mean(0).cpu().tolist(),
            'collapsed_channels': float((selected < collapse_threshold).float().sum(1).mean()),
            'collapse_fraction_per_channel': (selected < collapse_threshold).float().mean(0).cpu().tolist()}


def geographic_mesh(ax, longitude, latitude, values, **kwargs):
    longitude, latitude, values = np.asarray(longitude), np.asarray(latitude), np.asarray(values)
    if values.shape != (len(latitude), len(longitude)):
        raise ValueError('Raster shape differs from geographic coordinates')
    return ax.pcolormesh(longitude, latitude, np.ma.masked_invalid(values), shading='nearest', rasterized=True, **kwargs)


class TemporalVariation:
    """Consecutive changes on a fixed geographic crop, excluding long data gaps."""
    def __init__(self):
        self.previous = None
        self.changes = []

    def add(self, values, support, timestamp):
        values, support = values.detach().float().cpu(), support.detach().bool().cpu()
        time = datetime.fromisoformat(timestamp)
        if self.previous is not None:
            old, mask, previous_time = self.previous
            minutes = (time-previous_time).total_seconds()/60
            overlap = support & mask
            if 0 < minutes <= 45 and overlap.any():
                diff = torch.where(overlap, values-old, 0.)
                change = torch.sqrt(diff.square().sum()/(overlap.sum()*values.shape[0]))
                self.changes.append(float(change)*30/minutes)
        self.previous = values.clone(), support.clone(), time

    def summary(self):
        return {'valid_pairs': len(self.changes),
                'mean_rms_change_per_30min': float(np.mean(self.changes)) if self.changes else None,
                'definition': 'Same reference geography, overlapping valid receptive fields, successive scans at most 45 minutes apart; feature change is not cloud motion truth'}
