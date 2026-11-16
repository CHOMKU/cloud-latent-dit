"""Strict radiometry, whole-day partitions, reusable caches and spatial samples."""
from __future__ import annotations

from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import time

import h5py
import numpy as np

from .reliability import projection_identity, require_projection

ROOT = Path(__file__).resolve().parents[1]
PATTERN = re.compile(r'^(3[RS]IMG)_(\d{2}[A-Z]{3}\d{4})_(\d{4})_L1C_ASIA_MER_.*\.h5$')


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(temp, path)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def config_load(path=None):
    path = Path(path or ROOT / 'config.json').resolve()
    cfg = json.loads(path.read_text(encoding='utf-8'))
    for key in ['cache_dir', 'runs_dir', 'reference_file', 'reference_manifest', 'reference_selection']:
        cfg[key] = str((path.parent / cfg[key]).resolve())
    return cfg


def parse_source(path):
    path = Path(path)
    m = PATTERN.match(path.name)
    if not m:
        raise ValueError(f'Unrecognised source: {path.name}')
    t = datetime.strptime(m[2] + m[3], '%d%b%Y%H%M').replace(tzinfo=timezone.utc)
    return {'source': str(path.resolve()), 'sensor': m[1], 'time_utc': t.isoformat(), 'day': t.date().isoformat()}


def deduplicate(records):
    selected, discarded = {}, []
    for row in sorted(records, key=lambda x: x['source']):
        key = (row['sensor'], row['time_utc'])
        if key in selected:
            discarded.append(selected[key])
        selected[key] = row
    return sorted(selected.values(), key=lambda r: (r['time_utc'], r['sensor'])), discarded


def split_days(records):
    days = sorted({r['day'] for r in records})
    if len(days) < 7:
        raise ValueError('At least seven distinct days are required for chronological partitions')
    first, second = int(len(days) * .70), int(len(days) * .85)
    groups = {'train': set(days[:first]), 'validation': set(days[first:second]), 'test': set(days[second:])}
    return {key: [r for r in records if r['day'] in group] for key, group in groups.items()}


def condition_vector(time_utc, latitude, longitude):
    t = datetime.fromisoformat(time_utc)
    hour = t.hour + t.minute / 60 + longitude / 15
    annual = (t.timetuple().tm_yday - 1 + (t.hour + t.minute / 60) / 24) / 365.25
    return np.asarray([np.sin(2*np.pi*hour/24), np.cos(2*np.pi*hour/24),
                       np.sin(2*np.pi*annual), np.cos(2*np.pi*annual),
                       (latitude-21.5)/16.5, (longitude-83)/16], np.float32)


def read_calibrated(f, channels, rows, cols):
    result = []
    for channel in channels:
        key = channel + '_TEMP'
        if channel not in f or key not in f or '_FillValue' not in f[channel].attrs:
            raise ValueError(f'Missing calibrated data/metadata for {channel}')
        raw = f[channel][0, rows, cols].astype(np.int64)
        lut = np.asarray(f[key][...]).squeeze()
        if lut.ndim != 1 or lut.size < 2:
            raise ValueError(f'Invalid calibration LUT: {key}')
        valid = (raw >= 0) & (raw < len(lut)) & (raw != np.asarray(f[channel].attrs['_FillValue']).item())
        values = lut[np.clip(raw, 0, len(lut)-1)].astype(np.float32)
        valid &= np.isfinite(values) & (values > 100) & (values < 400)
        if '_FillValue' in f[key].attrs:
            valid &= values != np.asarray(f[key].attrs['_FillValue']).item()
        result.append(np.where(valid, values, np.nan))
    return np.stack(result)


def reference_bundle(cfg, normalization):
    with np.load(cfg['reference_file'], allow_pickle=False) as f:
        image = np.stack([f[k+'_TEMP'] for k in cfg['channels']]).astype(np.float32)
        support = f['screened_clear_candidate_mask'].astype(bool)
        latitude, longitude = f['latitude'].copy(), f['longitude'].copy()
        timestamp = str(f['time_utc'])
    valid = np.isfinite(image) & support[None]
    mean = np.asarray(normalization['mean'], np.float32)[:, None, None]
    std = np.asarray(normalization['std'], np.float32)[:, None, None]
    return {'x': np.where(valid, (image-mean)/std, 0).astype(np.float32), 'valid': valid,
            'condition': condition_vector(timestamp, float(latitude.mean()), float(longitude.mean())),
            'latitude': latitude, 'longitude': longitude, 'time_utc': timestamp}


def prepare(cfg, limit=None):
    from extract_reference import coordinates
    out = Path(cfg['cache_dir'])
    frames = out / 'frames'
    frames.mkdir(parents=True, exist_ok=True)
    rows, rejects = [], []
    for path in Path(cfg['raw_root']).rglob('*.h5'):
        try:
            r = parse_source(path)
        except ValueError:
            continue
        if '2026-07-01' <= r['day'] < '2026-10-01':
            stat = path.stat()
            rows.append({**r, 'source_bytes': stat.st_size, 'source_mtime_ns': stat.st_mtime_ns})
    rows, duplicates = deduplicate(rows)
    counts = dict(Counter(r['sensor']+'_'+r['day'][:7] for r in rows))
    selected = [r for r in rows if r['sensor'] == cfg['sensor']]
    if limit:
        selected = [selected[i] for i in np.linspace(0, len(selected)-1, min(limit, len(selected)), dtype=int)]
    if not selected:
        raise ValueError('No selected July–September data')
    selection = json.loads(Path(cfg['reference_selection']).read_text())
    reference_meta = json.loads(Path(cfg['reference_manifest']).read_text())
    with h5py.File(selection['source'], 'r') as f:
        longitude, latitude = coordinates(f)
        raw_x, raw_y = f['X'][...], f['Y'][...]
        reference_projection = projection_identity(f)
    w, e, s, n = cfg['domain']
    ry = np.flatnonzero((latitude >= s) & (latitude <= n))
    cx = np.flatnonzero((longitude >= w) & (longitude <= e))
    r0, r1, c0, c1 = int(ry[0]), int(ry[-1])+1, int(cx[0]), int(cx[-1])+1
    rr0, rr1 = reference_meta['row_slice_start_stop']
    rc0, rc1 = reference_meta['column_slice_start_stop']
    if not (r0 <= rr0 < rr1 <= r1 and c0 <= rc0 < rc1 <= c1):
        raise ValueError('Reference region is outside training domain')
    with np.load(cfg['reference_file'], allow_pickle=False) as ref:
        np.testing.assert_allclose(ref['latitude'], latitude[rr0:rr1], atol=1e-9)
        np.testing.assert_allclose(ref['longitude'], longitude[rc0:rc1], atol=1e-9)
    grid = {'raw_window': [r0, r1, c0, c1], 'shape': [r1-r0, c1-c0],
            'latitude': latitude[r0:r1].tolist(), 'longitude': longitude[c0:c1].tolist(),
            'reference_window': [rr0-r0, rr1-r0, rc0-c0, rc1-c0]}
    ref_hash = hashlib.sha256(Path(cfg['reference_file']).read_bytes()).hexdigest()
    signature = digest({'channels': cfg['channels'], 'grid': grid, 'storage': 'float16_kelvin_v1'})
    start = time.monotonic()

    def process(rec):
        key = Path(rec['source']).stem
        cache = frames / (key + '.npy')
        meta = frames / (key + '.json')
        identity = digest({**rec, 'preprocessing': signature})
        # Check source projection even when reusing a previously calibrated cache.
        with h5py.File(rec['source'], 'r') as f:
            require_projection(f, reference_projection)
        if cache.exists() and meta.exists():
            previous = json.loads(meta.read_text())
            if previous.get('identity') == identity and cache.stat().st_size == previous['cache_bytes']:
                return previous
        with h5py.File(rec['source'], 'r') as f:
            if not np.array_equal(f['X'][...], raw_x) or not np.array_equal(f['Y'][...], raw_y):
                raise ValueError('Source grid differs from reference grid')
            for channel in cfg['channels']:
                if f[channel].shape[-2:] != (len(raw_y), len(raw_x)):
                    raise ValueError('Channel shape differs from projection grid')
            values = read_calibrated(f, cfg['channels'], slice(r0, r1), slice(c0, c1))
            start_utc = bytes(f.attrs['Acquisition_Start_Time']).decode()
            end_utc = bytes(f.attrs['Acquisition_End_Time']).decode()
        valid = np.isfinite(values)
        fraction = float(valid.mean())
        if fraction < .8:
            raise ValueError(f'Insufficient valid domain pixels: {fraction:.3f}')
        stored = values.astype(np.float16)
        error = float(np.max(np.abs(stored[valid].astype(np.float32)-values[valid])))
        if error > .126:
            raise ValueError('Unexpected float16 quantization error')
        temp = cache.with_suffix('.tmp')
        with temp.open('wb') as handle:
            np.save(handle, stored, allow_pickle=False)
        os.replace(temp, cache)
        result = {**rec, 'cache': str(cache), 'cache_bytes': cache.stat().st_size,
                  'identity': identity, 'valid_fraction': fraction, 'max_quantization_error_K': error,
                  'acquisition_start_utc': start_utc, 'acquisition_end_utc': end_utc}
        atomic_json(meta, result)
        return result

    accepted = []
    atomic_json(out/'status.json', {'state': 'preparing', 'total': len(selected), 'completed': 0})
    with ThreadPoolExecutor(max_workers=cfg.get('prepare_workers', 3)) as pool:
        tasks = {pool.submit(process, r): r for r in selected}
        for future in as_completed(tasks):
            rec = tasks[future]
            try:
                accepted.append(future.result())
            except Exception as exc:
                rejects.append({'source': rec['source'], 'reason': str(exc)})
            done = len(accepted)+len(rejects)
            if done % 50 == 0 or done == len(selected):
                state = {'state': 'preparing', 'total': len(selected), 'completed': done, 'accepted': len(accepted), 'rejected': len(rejects), 'elapsed_seconds': round(time.monotonic()-start, 1)}
                atomic_json(out/'status.json', state)
                print(json.dumps(state), flush=True)
    accepted.sort(key=lambda r: r['time_utc'])
    splits = split_days(accepted)
    total, sums, sums_sq = np.zeros(2), np.zeros(2), np.zeros(2)
    for rec in splits['train']:
        x = np.load(rec['cache'], mmap_mode='r')[:, ::16, ::16].astype(np.float64)
        good = np.isfinite(x)
        total += good.sum((1, 2))
        sums += np.where(good, x, 0).sum((1, 2))
        sums_sq += np.where(good, x*x, 0).sum((1, 2))
    if np.any(total == 0):
        raise ValueError('No valid training normalization samples')
    mean = sums/total
    std = np.sqrt(np.maximum(sums_sq/total-mean*mean, 25))
    normalization = {'mean': mean.tolist(), 'std': std.tolist(), 'sample_count': total.astype(int).tolist(), 'source_split': 'train', 'spatial_sampling_stride': 16}
    for name, records in splits.items():
        for rec in records:
            rec['split'] = name
    manifest = {'version': 1, 'projection_metadata': reference_projection, 'projection_audit': 'Every accepted raw source checked before cache reuse', 'channels': cfg['channels'], 'sensor': cfg['sensor'], 'grid': grid,
                'reference_file': cfg['reference_file'], 'reference_sha256': ref_hash,
                'normalization': normalization, 'archive_counts': counts, 'records': accepted,
                'duplicates': duplicates, 'rejected': rejects, 'smoke_limited': limit is not None,
                'split_days': {k: sorted({r['day'] for r in v}) for k, v in splits.items()},
                'split_counts': {k: len(v) for k, v in splits.items()},
                'storage_note': 'Calibrated float16 Kelvin; invalid pixels NaN; per-file quantization bound recorded. Source identity uses path/size/mtime, not a full-file content hash.'}
    manifest['fingerprint'] = digest({'records': [(r['identity'], r['split']) for r in accepted], 'reference': ref_hash, 'normalization': normalization, 'grid': grid})
    atomic_json(out/'manifest.json', manifest)
    atomic_json(out/'status.json', {'state': 'complete', 'accepted': len(accepted), 'rejected': len(rejects), 'fingerprint': manifest['fingerprint'], 'elapsed_seconds': round(time.monotonic()-start, 1)})
    print(json.dumps({'prepared': len(accepted), 'split_counts': manifest['split_counts'], 'shape': grid['shape'], 'normalization': normalization}), flush=True)
    return manifest


class TileDataset:
    def __init__(self, manifest, split, tiles_per_frame=2, seed=42, tile_size=128, max_frames=None):
        self.manifest, self.grid = manifest, manifest['grid']
        self.records = [r for r in manifest['records'] if r['split'] == split]
        if max_frames and len(self.records) > max_frames:
            self.records = [self.records[i] for i in np.linspace(0, len(self.records)-1, max_frames, dtype=int)]
        self.tiles, self.seed, self.size, self.epoch = tiles_per_frame, seed, tile_size, 0
        self.mean = np.asarray(manifest['normalization']['mean'], np.float32)[:, None, None]
        self.std = np.asarray(manifest['normalization']['std'], np.float32)[:, None, None]
        self._cache = OrderedDict()

    def __len__(self):
        return len(self.records)*self.tiles

    def set_epoch(self, epoch):
        self.epoch = epoch

    def frame(self, record):
        key = record['cache']
        if key not in self._cache:
            self._cache[key] = np.load(key, mmap_mode='r', allow_pickle=False)
        self._cache.move_to_end(key)
        while len(self._cache) > 8:
            _, old = self._cache.popitem(last=False)
            old._mmap.close()
        return self._cache[key]

    def normalize(self, values):
        values = values.astype(np.float32)
        valid = np.isfinite(values)
        return np.where(valid, (values-self.mean)/self.std, 0).astype(np.float32), valid

    def __getitem__(self, index):
        record = self.records[index//self.tiles]
        frame = self.frame(record)
        h, w = frame.shape[-2:]
        if min(h, w) < self.size:
            raise ValueError('Training tile exceeds domain')
        rng = np.random.default_rng(self.seed + self.epoch*1000003 + index)
        row, col = int(rng.integers(0, h-self.size+1)), int(rng.integers(0, w-self.size+1))
        x, valid = self.normalize(frame[:, row:row+self.size, col:col+self.size])
        a, b, c, d = self.grid['reference_window']
        rx, rv = self.normalize(frame[:, a:b, c:d])
        lat, lon = self.grid['latitude'], self.grid['longitude']
        cond = condition_vector(record['time_utc'], lat[row+self.size//2], lon[col+self.size//2])
        rc = condition_vector(record['time_utc'], float(np.mean(lat[a:b])), float(np.mean(lon[c:d])))
        return {'x': x, 'valid': valid, 'condition': cond, 'reference_x': rx, 'reference_valid': rv,
                'reference_condition': rc, 'row': row, 'column': col, 'frame_index': index//self.tiles}
