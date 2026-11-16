"""Geolocated full-scene inference; background outputs are explicitly estimates."""
from datetime import datetime
import hashlib
from pathlib import Path

import h5py
import numpy as np
import torch

from .data import parse_source, read_calibrated
from .model import latent_support
from .train import load_checkpoint


def condition_field(time_utc, latitude, longitude):
    t = datetime.fromisoformat(time_utc)
    longitude, latitude = np.meshgrid(longitude, latitude)
    hour = t.hour+t.minute/60+longitude/15
    year = (t.timetuple().tm_yday-1+(t.hour+t.minute/60)/24)/365.25
    return np.stack([np.sin(2*np.pi*hour/24), np.cos(2*np.pi*hour/24),
                     np.full_like(latitude, np.sin(2*np.pi*year)), np.full_like(latitude, np.cos(2*np.pi*year)),
                     (latitude-21.5)/16.5, (longitude-83)/16]).astype(np.float32)


@torch.no_grad()
def predict_arrays(model, checkpoint, values, latitude, longitude, time_utc, device='cpu'):
    values = np.asarray(values, np.float32)
    latitude, longitude = np.asarray(latitude), np.asarray(longitude)
    if values.ndim != 3 or values.shape[0] != 2 or values.shape[1:] != (len(latitude), len(longitude)):
        raise ValueError('Channel, image and geographic coordinate shapes disagree')
    model = model.to(device).eval()
    mean = np.asarray(checkpoint['normalization']['mean'], np.float32)[:, None, None]
    std = np.asarray(checkpoint['normalization']['std'], np.float32)[:, None, None]
    valid = np.isfinite(values)
    x = torch.from_numpy(np.where(valid, (values-mean)/std, 0)).unsqueeze(0).to(device)
    mask = torch.from_numpy(valid).unsqueeze(0).to(device)
    cond = torch.from_numpy(condition_field(time_utc, latitude[::8], longitude[::8])).unsqueeze(0).to(device)
    split = checkpoint['kind'] == 'split'
    output = model(x, mask, cond, background=True) if split else model(x, mask, cond)
    support = latent_support(mask)[0, 0].cpu().numpy()
    def physical(tensor):
        return np.where(valid, tensor[0].float().cpu().numpy()*std+mean, np.nan)
    result = {'input_K': values, 'reconstruction_K': physical(output['reconstruction']),
              'earth_latent': output['earth'][0].float().cpu().numpy(),
              'latitude': latitude, 'longitude': longitude, 'latent_latitude': latitude[::8],
              'latent_longitude': longitude[::8], 'valid_input_mask': valid, 'valid_latent_mask': support,
              'time_utc': np.array(time_utc), 'output_note': np.array('Latents are learned features; a cloud-zero background is a model estimate, not retrieved surface truth.')}
    if split:
        result['cloud_latent'] = output['cloud'][0].float().cpu().numpy()
        result['background_estimate_K'] = physical(output['background'])
        result['cloud_reconstruction_effect_K'] = result['reconstruction_K']-result['background_estimate_K']
    return result


def infer_source(checkpoint_path, source, output_path, device=None):
    from extract_reference import coordinates
    model, checkpoint = load_checkpoint(checkpoint_path)
    record = parse_source(source)
    if record['sensor'] != checkpoint['sensor']:
        raise ValueError('Sensor differs from training instrument; cross-sensor use is unvalidated')
    grid = checkpoint['grid']
    r0, r1, c0, c1 = grid['raw_window']
    with h5py.File(source, 'r') as f:
        lon, lat = coordinates(f)
        if not np.allclose(lat[r0:r1], grid['latitude'], atol=1e-8) or not np.allclose(lon[c0:c1], grid['longitude'], atol=1e-8):
            raise ValueError('Source geographic grid does not match checkpoint')
        values = read_calibrated(f, checkpoint['channels'], slice(r0, r1), slice(c0, c1))
    result = predict_arrays(model, checkpoint, values, lat[r0:r1], lon[c0:c1], record['time_utc'], device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    result['source'] = np.array(str(Path(source).resolve()))
    result['source_sha256'] = np.array(hashlib.sha256(Path(source).read_bytes()).hexdigest())
    result['checkpoint_sha256'] = np.array(hashlib.sha256(Path(checkpoint_path).read_bytes()).hexdigest())
    result['data_fingerprint'] = np.array(checkpoint['data_fingerprint'])
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, **result)
    return result
