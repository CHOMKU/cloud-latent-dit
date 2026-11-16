"""Reproducible two-stage training with explicit resume and validation selection."""
from __future__ import annotations
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import TileDataset, reference_bundle, atomic_json, digest
from .model import Autoencoder, SplitAutoencoder, latent_support
from .losses import masked_huber, split_objective, reference_alignment
from .reliability import commit_training_checkpoint, repair_best_checkpoint, selected_state, verify_reference_identity


def validate_manifest(manifest, cfg):
    if manifest['normalization'].get('source_split') != 'train':
        raise ValueError('Normalization must use training data only')
    if manifest['channels'] != cfg['channels'] or manifest['sensor'] != cfg['sensor']:
        raise ValueError('Manifest channels/sensor mismatch')
    groups = {k: {r['day'] for r in manifest['records'] if r['split'] == k} for k in ['train', 'validation', 'test']}
    if any(not g for g in groups.values()):
        raise ValueError('Every chronological partition must be nonempty')
    if not max(groups['train']) < min(groups['validation']) or not max(groups['validation']) < min(groups['test']):
        raise ValueError('Dates overlap or are not chronological')
    if any(not '2026-07-01' <= r['day'] < '2026-10-01' for r in manifest['records']):
        raise ValueError('Only July–September frames may enter the partitions')
    expected = hashlib.sha256(Path(cfg['reference_file']).read_bytes()).hexdigest()
    if expected != manifest['reference_sha256']:
        raise ValueError('Reference file changed since preparation')


def save_checkpoint(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    torch.save(payload, temp)
    os.replace(temp, path)


def load_checkpoint(path, expected_fingerprint=None):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if expected_fingerprint and checkpoint['data_fingerprint'] != expected_fingerprint:
        raise ValueError('Checkpoint does not match data/reference fingerprint')
    model = Autoencoder() if checkpoint['kind'] == 'autoencoder' else SplitAutoencoder()
    model.load_state_dict(checkpoint['model'])
    model.eval()
    return model, checkpoint


def on_device(batch, device):
    return {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}


def make_clear(cfg, manifest, device):
    arrays = reference_bundle(cfg, manifest['normalization'])
    clear = {k: torch.from_numpy(arrays[k]).unsqueeze(0).to(device) for k in ['x', 'valid', 'condition']}
    return clear, latent_support(clear['valid']), arrays


def stage_loss(model, batch, clear, ref_support, target, cfg):
    result = model(batch['x'], batch['valid'], batch['condition'])
    if model.kind == 'autoencoder':
        loss = masked_huber(result['reconstruction'], batch['x'], batch['valid'])
        return loss, {'reconstruction': loss}, result
    n = min(cfg['reference_batch'], batch['x'].shape[0])
    region = {'x': batch['reference_x'][:n], 'valid': batch['reference_valid'][:n], 'condition': batch['reference_condition'][:n]}
    rout = model(region['x'], region['valid'], region['condition'])
    cout = model(clear['x'], clear['valid'], clear['condition'], background=True)
    loss, parts = split_objective(result, batch, rout, region, cout, clear, target, ref_support, cfg['loss_weights'])
    return loss, parts, result


@torch.no_grad()
def validation(model, loader, clear, support, target, cfg, device, max_steps=None):
    model.eval()
    components, total_samples = {}, 0
    absolute, squared, pixels = np.zeros(2), np.zeros(2), np.zeros(2)
    std = torch.tensor(cfg['_normalization']['std'], device=device)[None, :, None, None]
    for step, batch in enumerate(loader):
        if max_steps is not None and step >= max_steps:
            break
        batch = on_device(batch, device)
        loss, parts, result = stage_loss(model, batch, clear, support, target, cfg)
        n = batch['x'].shape[0]
        for key, value in {'objective': loss, **parts}.items():
            components[key] = components.get(key, 0.) + float(value)*n
        difference = (result['reconstruction']-batch['x'])*std
        good = batch['valid']
        absolute += torch.where(good, difference.abs(), 0).sum((0, 2, 3)).cpu().numpy()
        squared += torch.where(good, difference.square(), 0).sum((0, 2, 3)).cpu().numpy()
        pixels += good.sum((0, 2, 3)).cpu().numpy()
        total_samples += n
    if total_samples == 0:
        raise ValueError('Empty validation loader')
    result = {k: v/total_samples for k, v in components.items()}
    result.update(mae_K=(absolute/np.maximum(pixels, 1)).tolist(), rmse_K=np.sqrt(squared/np.maximum(pixels, 1)).tolist(), samples=total_samples)
    return result


def fit_stage(model, cfg, manifest, path, seed, epochs, device, clear, support, target=None, smoke_steps=None, teacher_sha256=None):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    signature_fields = {'config': cfg, 'seed': seed, 'kind': model.kind, 'epochs': epochs, 'smoke_steps': smoke_steps}
    legacy_signature = digest(signature_fields)
    if model.kind == 'split':
        if not teacher_sha256:
            raise ValueError('Split training requires a frozen teacher identity')
        signature_fields['teacher_sha256'] = teacher_sha256
    signature = digest(signature_fields)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])
    training = TileDataset(manifest, 'train', cfg['tiles_per_frame'], seed, cfg['tile_size'])
    val_data = TileDataset(manifest, 'validation', 1, 2026, cfg['tile_size'], cfg['validation_frames'])
    val_loader = DataLoader(val_data, batch_size=cfg['batch_size'], shuffle=False, num_workers=0)
    first_epoch, best_score, selection = 0, float('inf'), None
    if (path/'last.pt').exists():
        _, saved = load_checkpoint(path/'last.pt', manifest['fingerprint'])
        if model.kind == 'split':
            frozen_path = path.parent/'reference_latent.npz'
            if not frozen_path.exists():
                raise ValueError('Resume requires the original frozen reference archive')
            verify_reference_identity(frozen_path, teacher_sha256, manifest['fingerprint'], manifest['reference_sha256'])
            if saved.get('teacher_sha256') not in [None, teacher_sha256]:
                raise ValueError('Resume teacher identity mismatch')
        legacy_ok = 'teacher_sha256' not in saved and saved['run_signature'] == legacy_signature
        if saved['run_signature'] != signature and not legacy_ok:
            raise ValueError(f'Resume configuration mismatch: {path}')
        selection = repair_best_checkpoint(path, saved)
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        first_epoch, best_score = saved['epoch'], saved['best_score']
        torch.set_rng_state(saved['torch_rng'])
        if device.type == 'cuda' and saved['cuda_rng']:
            torch.cuda.set_rng_state_all(saved['cuda_rng'])
        if first_epoch >= epochs:
            return path/'best.pt'
    started = time.monotonic()
    coverage = np.zeros((int(np.ceil(manifest['grid']['shape'][0]/32)), int(np.ceil(manifest['grid']['shape'][1]/32))), np.int64)
    if (path/'training_coverage.npy').exists():
        coverage = np.load(path/'training_coverage.npy')
    amp_enabled = device.type == 'cuda' and torch.cuda.is_bf16_supported()
    for epoch in range(first_epoch, epochs):
        training.set_epoch(epoch)
        generator = torch.Generator().manual_seed(seed*1009+epoch)
        loader = DataLoader(training, batch_size=cfg['batch_size'], shuffle=True, generator=generator, num_workers=cfg.get('num_workers', 0), pin_memory=device.type == 'cuda')
        model.train()
        sums, seen, batches = {}, 0, 0
        for step, batch in enumerate(loader):
            if smoke_steps is not None and step >= smoke_steps:
                break
            for row, col in zip(batch['row'].tolist(), batch['column'].tolist()):
                coverage[row//32:min(coverage.shape[0], (row+cfg['tile_size']+31)//32), col//32:min(coverage.shape[1], (col+cfg['tile_size']+31)//32)] += 1
            batch = on_device(batch, device)
            optimizer.zero_grad(set_to_none=True)
            ctx = torch.autocast('cuda', dtype=torch.bfloat16) if amp_enabled else nullcontext()
            with ctx:
                loss, parts, _ = stage_loss(model, batch, clear, support, target, cfg)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Non-finite {model.kind} loss at epoch {epoch+1}, batch {step}')
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            if not torch.isfinite(norm):
                raise FloatingPointError('Non-finite gradient')
            optimizer.step()
            n = batch['x'].shape[0]
            seen += n
            batches += 1
            for key, value in {'objective': loss, **parts}.items():
                sums[key] = sums.get(key, 0.)+float(value.detach())*n
            if step % 50 == 0:
                atomic_json(path/'status.json', {'state': 'training', 'epoch': epoch+1, 'epochs': epochs, 'batch': step+1, 'batches': min(len(loader), smoke_steps) if smoke_steps else len(loader), 'samples_this_epoch': seen, 'elapsed_seconds': round(time.monotonic()-started, 1)})
        if not seen:
            raise ValueError('No training samples consumed')
        val = validation(model, val_loader, clear, support, target, cfg, device, smoke_steps)
        improved = val['objective'] < best_score
        best_score = min(best_score, val['objective'])
        log = {'epoch': epoch+1, 'training': {k: v/seen for k, v in sums.items()}, 'validation': val, 'samples': seen, 'batches': batches, 'seconds': round(time.monotonic()-started, 2), 'best': improved}
        with (path/'history.jsonl').open('a', encoding='utf-8') as f:
            f.write(json.dumps(log, allow_nan=False)+'\n')
        if improved:
            selection = selected_state(epoch+1, best_score, val, model.state_dict())
        payload = {'version': 2, 'selection': selection, 'teacher_sha256': teacher_sha256, 'kind': model.kind, 'epoch': epoch+1, 'seed': seed, 'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'best_score': best_score, 'validation': val, 'run_signature': signature,
                   'data_fingerprint': manifest['fingerprint'], 'reference_sha256': manifest['reference_sha256'], 'normalization': manifest['normalization'], 'grid': manifest['grid'], 'channels': manifest['channels'], 'sensor': manifest['sensor'], 'config': cfg, 'torch_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state_all() if device.type == 'cuda' else [], 'smoke': smoke_steps is not None or manifest.get('smoke_limited', False)}
        commit_training_checkpoint(path, payload)
        np.save(path/'training_coverage.npy', coverage)
        atomic_json(path/'status.json', {'state': 'complete' if epoch+1 == epochs else 'training', 'epoch': epoch+1, 'epochs': epochs, 'validation': val, 'best_objective': best_score, 'sampled_coverage_fraction_32px_cells': float(np.mean(coverage > 0)), 'elapsed_seconds': round(time.monotonic()-started, 1)})
        print(json.dumps({'stage': str(path.name), 'seed': seed, **log}), flush=True)
    return path/'best.pt'


def export_reference(teacher, teacher_path, clear, support, arrays, path, manifest):
    teacher_hash = hashlib.sha256(Path(teacher_path).read_bytes()).hexdigest()
    verify_reference_identity(path, teacher_hash, manifest['fingerprint'], manifest['reference_sha256'])
    with torch.no_grad():
        z = teacher(clear['x'], clear['valid'], clear['condition'])['earth'].detach()
    if not support.any():
        raise ValueError('Reference has no valid encoder receptive fields')
    if Path(path).exists():
        with np.load(path, allow_pickle=False) as frozen:
            if not np.allclose(frozen['earth_latent'], z.float().cpu().numpy(), atol=1e-5, rtol=1e-5):
                raise ValueError('Frozen target values do not match the teacher')
        return z
    np.savez_compressed(path, earth_latent=z.float().cpu().numpy(), valid_latent_support=support.cpu().numpy(),
                        latitude=arrays['latitude'][::8], longitude=arrays['longitude'][::8],
                        teacher_sha256=np.array(hashlib.sha256(Path(teacher_path).read_bytes()).hexdigest()),
                        reference_sha256=np.array(manifest['reference_sha256']), data_fingerprint=np.array(manifest['fingerprint']),
                        normalization=np.array(json.dumps(manifest['normalization'])), status=np.array('Clear-sky weak-reference embedding; not a pure Earth measurement'))
    return z


def run_experiment(cfg, manifest, out, seeds=None, smoke_steps=None, ablation=True, device=None):
    validate_manifest(manifest, cfg)
    cfg = {**cfg, '_normalization': manifest['normalization']}
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    torch.set_num_threads(min(6, os.cpu_count() or 2))
    seeds = seeds or cfg.get('seeds', [42, 137])
    clear, support, arrays = make_clear(cfg, manifest, device)
    metadata = {'state': 'training', 'data_fingerprint': manifest['fingerprint'], 'reference_sha256': manifest['reference_sha256'], 'seeds': seeds, 'device': str(device), 'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None, 'smoke_steps': smoke_steps, 'label': 'Retrospective representation experiment using an October prior'}
    atomic_json(out/'status.json', metadata)
    atomic_json(out/'config.json', cfg)
    completed = []
    try:
        for seed in seeds:
            torch.manual_seed(seed)
            if device.type == 'cuda':
                torch.cuda.manual_seed_all(seed)
            root = out/f'seed_{seed}'
            teacher = Autoencoder().to(device)
            teacher_path = fit_stage(teacher, cfg, manifest, root/'pretrain', seed, cfg['pretrain_epochs'], device, clear, support, smoke_steps=smoke_steps)
            teacher, _ = load_checkpoint(teacher_path, manifest['fingerprint'])
            teacher = teacher.to(device).eval().requires_grad_(False)
            teacher_hash = hashlib.sha256(Path(teacher_path).read_bytes()).hexdigest()
            if any((root/stage/'last.pt').exists() for stage in ['split', 'split_no_reference']) and not (root/'reference_latent.npz').exists():
                raise ValueError('Existing split run is missing its original frozen target')
            target = export_reference(teacher, teacher_path, clear, support, arrays, root/'reference_latent.npz', manifest)
            torch.manual_seed(seed+10000)
            student = SplitAutoencoder.from_teacher(teacher).to(device)
            fit_stage(student, cfg, manifest, root/'split', seed, cfg['split_epochs'], device, clear, support, target, smoke_steps, teacher_hash)
            completed.append(f'seed_{seed}/split/best.pt')
            if ablation and seed == seeds[0]:
                torch.manual_seed(seed+10000)
                control = SplitAutoencoder.from_teacher(teacher).to(device)
                control_cfg = {**cfg, 'loss_weights': {**cfg['loss_weights'], 'reference': 0.}}
                fit_stage(control, control_cfg, manifest, root/'split_no_reference', seed, cfg['split_epochs'], device, clear, support, target, smoke_steps, teacher_hash)
                completed.append(f'seed_{seed}/split_no_reference/best.pt')
                del control
            del teacher, student
            if device.type == 'cuda':
                torch.cuda.empty_cache()
        metadata.update(state='trained_smoke' if smoke_steps or manifest.get('smoke_limited') else 'trained', checkpoints=completed, note='Training complete; independent held-out evaluation is a separate step.')
        atomic_json(out/'status.json', metadata)
        return metadata
    except Exception as exc:
        atomic_json(out/'status.json', {**metadata, 'state': 'failed', 'error': repr(exc), 'completed_checkpoints': completed})
        raise
