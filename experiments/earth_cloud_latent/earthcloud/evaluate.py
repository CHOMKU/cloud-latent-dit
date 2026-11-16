"""Held-out diagnostics and reproducible plots, without physical cloud claims."""
from __future__ import annotations
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import TileDataset, reference_bundle, atomic_json
from .train import load_checkpoint, on_device, make_clear, validate_manifest
from .model import latent_support
from .losses import reference_alignment
from .inference import infer_source, predict_arrays
from .diagnostics import masked_latent_statistics, geographic_mesh, TemporalVariation


@torch.no_grad()
def measure(model, manifest, cfg, device, teacher_target, reference_support):
    data = TileDataset(manifest, 'test', 1, 2026, cfg['tile_size'])
    loader = DataLoader(data, batch_size=cfg['batch_size'], num_workers=0)
    model = model.to(device).eval()
    std = torch.tensor(manifest['normalization']['std'], device=device)[None, :, None, None]
    abs_sum, sq_sum, count = np.zeros(2), np.zeros(2), np.zeros(2)
    mean_baseline = np.zeros(2)
    metrics, total, feature_totals = {}, 0, {}
    temporal = {'earth': TemporalVariation(), 'cloud': TemporalVariation()}
    for batch in loader:
        batch = on_device(batch, device)
        output = model(batch['x'], batch['valid'], batch['condition'], background=True) if model.kind == 'split' else model(batch['x'], batch['valid'], batch['condition'])
        diff = (output['reconstruction']-batch['x'])*std
        valid = batch['valid']
        abs_sum += torch.where(valid, diff.abs(), 0).sum((0, 2, 3)).cpu().numpy()
        sq_sum += torch.where(valid, diff.square(), 0).sum((0, 2, 3)).cpu().numpy()
        mean_baseline += torch.where(valid, (batch['x']*std).abs(), 0).sum((0, 2, 3)).cpu().numpy()
        count += valid.sum((0, 2, 3)).cpu().numpy()
        support = latent_support(valid)
        n = batch['x'].shape[0]
        for name in ['earth', 'cloud']:
            if name in output:
                stats = masked_latent_statistics(output[name], support)
                good = stats.pop('valid_samples')
                if good:
                    aggregate = feature_totals.setdefault(name, {'samples': 0, 'values': {}})
                    aggregate['samples'] += good
                    for key, value in stats.items():
                        aggregate['values'][key] = aggregate['values'].get(key, 0)+np.asarray(value)*good
        region = model(batch['reference_x'], batch['reference_valid'], batch['reference_condition'])
        mask = latent_support(batch['reference_valid']) & reference_support
        align = reference_alignment(region['earth'], teacher_target, mask, True)
        metrics['reference_structural_mse'] = metrics.get('reference_structural_mse', 0)+float(align)*n
        for i, frame_index in enumerate(batch['frame_index'].tolist()):
            for name in temporal:
                if name in region:
                    temporal[name].add(region[name][i], mask[i], data.records[frame_index]['time_utc'])
        if model.kind == 'split':
            removal = ((output['reconstruction']-output['background'])*std).abs()
            value = torch.where(valid, removal, 0).sum()/valid.sum().clamp_min(1)
            metrics['cloud_zero_change_K'] = metrics.get('cloud_zero_change_K', 0)+float(value)*n
        total += n
    feature_metrics = {}
    for name, aggregate in feature_totals.items():
        feature_metrics[name] = {key: (value/aggregate['samples']).tolist() for key, value in aggregate['values'].items()}
        feature_metrics[name]['valid_samples'] = aggregate['samples']
        feature_metrics[name]['collapse_threshold'] = .001
        feature_metrics[name]['same_location_temporal_change'] = temporal[name].summary()
    return {'test_frames': total, 'test_days': len({r['day'] for r in data.records}), 'sample_definition': 'One deterministic spatial tile per test frame, seed 2026; all test frames included',
            'mae_K': (abs_sum/count).tolist(), 'rmse_K': np.sqrt(sq_sum/count).tolist(), 'training_mean_baseline_mae_K': (mean_baseline/count).tolist(),
            'masked_latent_statistics': feature_metrics, **{k: v/total for k, v in metrics.items()}}


@torch.no_grad()
def reference_diagnostics(model, cfg, manifest, device):
    clear, support, arrays = make_clear(cfg, manifest, device)
    model = model.to(device).eval()
    original = model(clear['x'], clear['valid'], clear['condition'], background=True)
    std = torch.tensor(manifest['normalization']['std'], device=device)[None, :, None, None]
    error = ((original['background']-clear['x'])*std).abs()
    result = {'clear_reference_background_mae_K': float((error*clear['valid']).sum()/clear['valid'].sum()),
              'clear_reference_cloud_rms': float(torch.sqrt((original['cloud'].square()*support).sum()/(support.sum()*64).clamp_min(1))),
              'temperature_perturbations': {}}
    for degrees in [-5., 5.]:
        changed = model(clear['x']+degrees/std, clear['valid'], clear['condition'])
        result['temperature_perturbations'][str(degrees)] = {'earth_structural_change': float(reference_alignment(changed['earth'], original['earth'], support, True)),
                                                         'cloud_rms': float(torch.sqrt((changed['cloud'].square()*support).sum()/(support.sum()*64).clamp_min(1)))}
    return result


def save_scene_plot(arrays, path, title):
    fig, axes = plt.subplots(1, 4, figsize=(15, 7))
    cloud_rms = np.sqrt(np.mean(arrays['cloud_latent']**2, axis=0))
    cloud_rms = np.where(arrays['valid_latent_mask'], cloud_rms, np.nan)
    fields = [arrays['input_K'][0], arrays['reconstruction_K'][0], arrays['background_estimate_K'][0], cloud_rms]
    titles = ['Observed TIR1 (K)', 'Reconstructed TIR1 (K)', 'Cloud code set to zero\nModel background estimate (K)', 'Cloud-related latent RMS\nArbitrary feature units']
    for i, (ax, field, label) in enumerate(zip(axes, fields, titles)):
        kwargs = {'vmin': 200, 'vmax': 310, 'cmap': 'gray_r'} if i < 3 else {'vmin': 0, 'vmax': max(.01, float(np.nanpercentile(field, 99))), 'cmap': 'magma'}
        lat_key, lon_key = ('latent_latitude', 'latent_longitude') if i == 3 else ('latitude', 'longitude')
        im = geographic_mesh(ax, arrays[lon_key], arrays[lat_key], field, **kwargs)
        ax.set_title(label, fontsize=10)
        ax.set_xlabel('Longitude (E)')
        fig.colorbar(im, ax=ax, shrink=.6)
    axes[0].set_ylabel('Latitude (N)')
    fig.suptitle(title+'\nA cloud code and inferred background are not independently validated physical retrievals.', fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


@torch.no_grad()
def synthetic_probe(model, checkpoint, cfg, manifest, output, device):
    # This October frame was not the training reference. Its clear label is still heuristic.
    path = Path(cfg['reference_file']).parent/'20261005T0345.npz'
    if not path.exists():
        return {'status': 'unavailable', 'reason': 'Held-out October morning crop not present'}
    with np.load(path) as f:
        clean = np.stack([f[k+'_TEMP'] for k in cfg['channels']]).astype(np.float32)
        latitude, longitude = f['latitude'], f['longitude']
        time_utc = str(f['time_utc'])
        eligible = f['roi_mask'] & np.isfinite(clean).all(0) & (clean[0] > 290) & (f['IMG_VIS_ALBEDO'] < 25)
    yy, xx = np.mgrid[:clean.shape[1], :clean.shape[2]]
    occlusion = (((yy-clean.shape[1]*.5)/(clean.shape[1]*.22))**2 + ((xx-clean.shape[2]*.5)/(clean.shape[2]*.22))**2 < 1) & eligible
    corrupted = clean.copy()
    corrupted[:, occlusion] -= 30.
    predicted = predict_arrays(model, checkpoint, corrupted, latitude, longitude, time_utc, device)
    with np.load(cfg['reference_file']) as f:
        template = np.stack([f[k+'_TEMP'] for k in cfg['channels']])
    def mae(values):
        return np.nanmean(np.abs(values-clean)[:, occlusion], axis=1).tolist()
    result = {'status': 'diagnostic_only', 'target_time_utc': time_utc, 'training_reference_time_utc': '2026-10-05T04:15:00+00:00',
              'target_label': 'Different morning frame, screened with warm-TIR and low-VIS heuristics; not independent ground truth',
              'perturbation': '30 K elliptical cold anomaly, not a radiative-transfer cloud simulation', 'occluded_pixels': int(occlusion.sum()),
              'corrupted_input_mae_K': mae(corrupted), 'model_background_mae_K': mae(predicted['background_estimate_K']), 'fixed_reference_template_mae_K': mae(template), 'reconstruction_mae_K': mae(predicted['reconstruction_K'])}
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.7))
    for ax, values, label in zip(axes, [clean[0], corrupted[0], predicted['background_estimate_K'][0], template[0]], ['Held-out morning target', 'Synthetic cold anomaly', 'Model background estimate', 'Fixed October template']):
        ax.imshow(values, cmap='gray_r', vmin=265, vmax=302, interpolation='nearest')
        ax.set_title(label, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle('Controlled diagnostic inside the reference region | Synthetic, not real-cloud validation', fontsize=12)
    fig.tight_layout()
    fig.savefig(output/'synthetic_probe.jpg', dpi=130)
    plt.close(fig)
    np.savez_compressed(output/'synthetic_probe.npz', clean_K=clean, corrupted_K=corrupted, background_K=predicted['background_estimate_K'], occlusion=occlusion)
    return result


@torch.no_grad()
def code_swap(model, manifest, cfg, output, device):
    records = [r for r in manifest['records'] if r['split'] == 'test' and 'T04:15:' in r['time_utc']]
    if len(records) < 2:
        return {'status': 'unavailable', 'reason': 'Fewer than two comparable local-time test scenes'}
    a, b, c, d = manifest['grid']['reference_window']
    scored = [(float(np.nanmedian(np.load(r['cache'], mmap_mode='r')[0, a:b, c:d])), r) for r in records]
    scored.sort(key=lambda pair: pair[0])
    selected = [scored[0][1], scored[-1][1]]
    ds = TileDataset(manifest, 'test', 1, tile_size=cfg['tile_size'])
    batches, outputs = [], []
    from .data import condition_vector
    lat, lon = manifest['grid']['latitude'][a:b], manifest['grid']['longitude'][c:d]
    for rec in selected:
        image = np.load(rec['cache'], mmap_mode='r')[:, a:b, c:d]
        x, valid = ds.normalize(image)
        batch = {'x': torch.from_numpy(x)[None].to(device), 'valid': torch.from_numpy(valid)[None].to(device), 'condition': torch.from_numpy(condition_vector(rec['time_utc'], float(np.mean(lat)), float(np.mean(lon))))[None].to(device)}
        batches.append(batch)
        outputs.append(model(**{k: batch[k] for k in ['x', 'valid', 'condition']}))
    swap = model.decode(outputs[0]['earth'], outputs[1]['cloud'], batches[0]['condition'], batches[0]['x'].shape[-2:])
    std = np.asarray(manifest['normalization']['std'])[:, None, None]
    mean = np.asarray(manifest['normalization']['mean'])[:, None, None]
    to_physical = lambda t: t[0].cpu().numpy()*std+mean
    fields = [to_physical(batches[0]['x'])[0], to_physical(batches[1]['x'])[0], to_physical(outputs[0]['reconstruction'])[0], to_physical(swap)[0]]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6))
    for ax, field, label in zip(axes, fields, ['Colder test observation', 'Warmer test observation', 'Colder-scene reconstruction', 'Earth from colder scene\nCloud code from warmer scene']):
        ax.imshow(field, cmap='gray_r', vmin=220, vmax=305, interpolation='nearest')
        ax.set_title(label, fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle('Same-location, same nominal UTC code swap | Descriptive diagnostic, not a labelled cloud test', fontsize=11)
    fig.tight_layout()
    fig.savefig(output/'code_swap.jpg', dpi=130)
    plt.close(fig)
    return {'sources': [r['source'] for r in selected], 'times_utc': [r['time_utc'] for r in selected], 'cloud_swap_change_K': float(np.mean(np.abs(fields[-1]-fields[-2])))}


def evaluate_run(cfg, manifest, run_dir, device=None):
    validate_manifest(manifest, cfg)
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(6)
    run_dir = Path(run_dir)
    status = json.loads((run_dir/'status.json').read_text())
    if status['state'] not in ['trained', 'trained_smoke']:
        raise ValueError('Training must finish before final test evaluation')
    report = run_dir/'report'
    report.mkdir(exist_ok=True)
    clear, support, arrays = make_clear(cfg, manifest, device)
    results = {'protocol': 'Retrospective July–September reconstruction/separation with an October clear-sky prior', 'data_fingerprint': manifest['fingerprint'], 'smoke': status['state'] == 'trained_smoke', 'models': {}, 'split_counts': manifest.get('split_counts'), 'excluded_sources': len(manifest.get('rejected', [])),
               'unavailable_validation': ['No independent real-cloud masks or true surface observations beneath opaque clouds', 'No labelled spatial-leakage classifier: geographic identity in cloud codes remains unvalidated', 'No causal historical forecasting claim with this future October reference']}
    for seed in status['seeds']:
        root = run_dir/f'seed_{seed}'
        teacher, _ = load_checkpoint(root/'pretrain'/'best.pt', manifest['fingerprint'])
        teacher = teacher.to(device).eval()
        with torch.no_grad():
            target = teacher(clear['x'], clear['valid'], clear['condition'])['earth']
        for stage in ['pretrain', 'split', 'split_no_reference']:
            path = root/stage/'best.pt'
            if not path.exists():
                continue
            model, cp = load_checkpoint(path, manifest['fingerprint'])
            model = model.to(device).eval()
            metrics = measure(model, manifest, cfg, device, target, support)
            metrics['selected_epoch'] = cp['epoch']
            if model.kind == 'split':
                metrics.update(reference_diagnostics(model, cfg, manifest, device))
            results['models'][f'seed_{seed}/{stage}'] = metrics
            print(json.dumps({'model': f'seed_{seed}/{stage}', **metrics}), flush=True)
            del model
        del teacher
    first = status['seeds'][0]
    primary_path = run_dir/f'seed_{first}'/'split'/'best.pt'
    model, cp = load_checkpoint(primary_path, manifest['fingerprint'])
    model = model.to(device).eval()
    results['synthetic_probe'] = synthetic_probe(model, cp, cfg, manifest, report, device)
    results['code_swap'] = code_swap(model, manifest, cfg, report, device)
    candidates = [r for r in manifest['records'] if r['split'] == 'test' and 'T04:15:' in r['time_utc']]
    chosen = candidates[len(candidates)//2] if candidates else next(r for r in manifest['records'] if r['split'] == 'test')
    full = infer_source(primary_path, chosen['source'], report/'india_latents.npz', device)
    save_scene_plot(full, report/'india_decomposition.jpg', 'India-wide held-out scene | '+chosen['time_utc'])
    # Show the October reference with the same full-scene inference API on the local patch.
    values = arrays['x']*np.asarray(manifest['normalization']['std'])[:, None, None]+np.asarray(manifest['normalization']['mean'])[:, None, None]
    values = np.where(arrays['valid'], values, np.nan)
    ref = predict_arrays(model, cp, values, arrays['latitude'], arrays['longitude'], arrays['time_utc'], device)
    np.savez_compressed(report/'clear_reference_latents.npz', **ref)
    save_scene_plot(ref, report/'clear_reference_decomposition.jpg', 'Screened October clear-reference region')
    results['scene_source'] = chosen['source']
    coverage = np.load(run_dir/f'seed_{first}'/'split'/'training_coverage.npy')
    results['training_coverage_fraction_32px_cells'] = float(np.mean(coverage > 0))
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(coverage, cmap='viridis', aspect='auto')
    ax.set(title='India-wide training tile coverage (32-pixel cells)', xlabel='West to east', ylabel='North to south')
    fig.colorbar(im, ax=ax, label='Tile visits')
    fig.tight_layout()
    fig.savefig(report/'training_coverage.jpg', dpi=110)
    plt.close(fig)
    atomic_json(report/'metrics.json', results)
    write_report(results, report)
    atomic_json(report/'status.json', {'state': 'complete', 'data_fingerprint': manifest['fingerprint'], 'models_evaluated': len(results['models']), 'metrics_file': 'metrics.json'})
    return results


def write_report(results, report):
    smoke = results.get('smoke', False)
    heading = '# SMOKE TEST - Earth/cloud pipeline check' if smoke else '# Earth/cloud representation experiment'
    description = 'This is a limited training smoke test for pipeline verification. Its metrics do not characterize a trained scientific model.' if smoke else 'The configured training run is complete. These are weakly supervised representations, not independently validated physical cloud/surface retrievals.'
    lines = [heading, '', description, '',
             f"Protocol: {results['protocol']}", '', f"Excluded source files: {results['excluded_sources']}. Partition counts: {results['split_counts']}.", '',
             '| Model | Selected epoch | TIR1 test MAE (K) | TIR2 test MAE (K) | Reference structural MSE |', '|---|---:|---:|---:|---:|']
    for name, m in results['models'].items():
        lines.append(f"| {name} | {m['selected_epoch']} | {m['mae_K'][0]:.3f} | {m['mae_K'][1]:.3f} | {m['reference_structural_mse']:.4f} |")
    lines += ['', 'Test reconstruction uses one fixed spatial tile per held-out frame; all held-out frames participate. This measures reconstruction, not cloud removal accuracy. Full-scene inference is shown separately.', '',
              f"All-domain training coverage: {100*results['training_coverage_fraction_32px_cells']:.1f}% of 32-pixel cells received at least one training tile.", '',
              '[India-wide decomposition](india_decomposition.jpg) · [Clear-reference diagnostic](clear_reference_decomposition.jpg) · [Code swap](code_swap.jpg) · [Synthetic probe](synthetic_probe.jpg) · [Training coverage](training_coverage.jpg)', '',
              '## Controlled cold-anomaly probe', '', 'A different October morning frame is used as a heuristic clear target. An ellipse is cooled by 30 K. This is a synthetic perturbation, not a physical cloud simulation or proof of performance on real clouds.', '',
              '```json', json.dumps(results['synthetic_probe'], indent=2), '```', '', '## Limitations', '']
    lines.extend('- '+s for s in results['unavailable_validation'])
    lines += ['', 'The October prior is later than the July–September imagery. These results cannot be reported as a leakage-free historical forecasting backtest.', '',
              'Full metrics, including masked per-channel variation, collapsed-channel counts, same-location temporal changes, temperature sensitivity, cloud-code removal effects, and selected epochs, are in [metrics.json](metrics.json). The numerical representations and geography are in `india_latents.npz` and `clear_reference_latents.npz`.']
    (report/'RESULTS.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
