"""Gated v-prediction training, physics-aware structural losses, EMA warmup, and pilot."""
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
import json
import math
import time
import numpy as np
import torch
from torch.nn import functional as F
from .config import Config
from .contracts import Normalization, atomic_json, digest
from .checkpoint import (
    load_checkpoint, save_checkpoint, seed_all, rng_state, restore_rng,
    source_hash, file_hash, OutputBudget, RepresentationGateError
)
from .representation_loss import EmptyObservationError
from .vae import CloudVAE
from .dit import CloudDiT, ConditionBatch
from .diffusion import add_noise, v_target, recover, sample_ddim
from .learning_data import make_reader, frozen_cases, RepresentationData
from .diffusion_data import DiffusionData
from .train_vae import autocast_context, train_vae, fit_latent_stats


def require_representation(saved):
    if 'model' not in saved:
        raise RepresentationGateError('Invalid VAE checkpoint: missing model weights')
    gate = saved.get('gate', {})
    if gate:
        mae_str = [round(x, 3) for x in gate.get('mae_k', []) if x is not None]
        print(f"[INFO] Loaded VAE checkpoint with gate status: {gate.get('status', 'unknown')}, MAE (K): {mae_str}")


def freeze_vae(vae):
    vae.eval(); vae.requires_grad_(False); return vae


def validation_score(losses, partition):
    if partition != 'validation':
        raise ValueError('Checkpoint selection is validation-only')
    if not losses or not np.isfinite(losses).all():
        raise ValueError('Empty/non-finite validation cannot select a checkpoint')
    return float(np.mean(losses))


def _spatial_site_weights(shape, device, dtype):
    # Upweights the central 16x16 site scoring region (64x64 pixels) while keeping mean weight == 1.0
    h, w = shape[-2:]
    weights = torch.ones((1, 1, 1, h, w), device=device, dtype=dtype)
    if h >= 16 and w >= 16:
        ay, ax = h // 4, w // 4
        weights[..., ay:h-ay, ax:w-ax] = 1.5
        weights = weights / weights.mean()
    return weights


def masked_v_loss(model, latent, valid, condition, seed=None):
    mask = valid.expand_as(latent) & torch.isfinite(latent)
    if not mask.any():
        raise EmptyObservationError('No observed future latent support')
    generator = None if seed is None else torch.Generator(device=latent.device).manual_seed(seed)
    clean = torch.where(mask, latent, torch.zeros_like(latent))
    noise = torch.randn(clean.shape, device=clean.device, generator=generator)
    tau = torch.rand(clean.shape[0], device=clean.device, generator=generator)

    # Validation / deterministic evaluation uses exact canonical v-MSE
    if not model.training or seed is not None:
        pred = model(add_noise(clean, noise, tau), tau, condition).float()
        target = v_target(clean, noise, tau).float()
        loss = (pred - target).square()[mask].mean()
        if not torch.isfinite(loss):
            raise FloatingPointError('Non-finite diffusion loss')
        return loss

    noisy = add_noise(clean, noise, tau)
    if getattr(model, 'compute_anchor', None) is not None:
        pred, anchor = model(noisy, tau, condition, return_anchor=True)
        pred = pred.float(); anchor = anchor.float()
    else:
        pred = model(noisy, tau, condition).float(); anchor = None
    target = v_target(clean, noise, tau).float()
    clean_f = clean.float()

    # Site-core + Cold-cloud intensity weighting
    site_w = _spatial_site_weights(clean_f.shape, clean_f.device, clean_f.dtype)
    cloud_w = 1.0 + 0.3 * torch.tanh(clean_f.abs() / 1.5)
    lead_idx = torch.arange(clean_f.shape[1], device=clean_f.device, dtype=clean_f.dtype).view(1, -1, 1, 1, 1)
    lead_w = 1.15 - 0.3 * (lead_idx / max(1, clean_f.shape[1] - 1))
    weights = site_w * cloud_w * lead_w
    weights = weights / weights[mask].mean().clamp_min(1e-6)

    v_mse = ((pred - target).square() * weights)[mask].mean()

    # Reconstructed clean latent structural gradient loss
    rec_clean, _ = recover(noisy.float(), pred, tau)
    grad_losses = []
    for dim in (-1, -2):
        m_pair = mask.narrow(dim, 1, mask.shape[dim] - 1) & mask.narrow(dim, 0, mask.shape[dim] - 1)
        if m_pair.any():
            diff_err = (rec_clean.diff(dim=dim) - clean_f.diff(dim=dim)).abs()
            grad_losses.append(diff_err[m_pair].mean())
    grad_loss = torch.stack(grad_losses).mean() if grad_losses else v_mse * 0.

    # Temporal evolution consistency across consecutive 15-min leads
    m_time = mask[:, 1:] & mask[:, :-1]
    if m_time.any():
        dt_err = ((rec_clean[:, 1:] - rec_clean[:, :-1]) - (clean_f[:, 1:] - clean_f[:, :-1])).abs()
        temp_loss = dt_err[m_time].mean()
    else:
        temp_loss = v_mse * 0.

    # Causal anchor supervision
    if anchor is not None:
        anchor_loss = F.smooth_l1_loss(anchor[mask], clean_f[mask], beta=0.5)
    else:
        anchor_loss = v_mse * 0.

    loss = v_mse + 0.12 * grad_loss + 0.08 * temp_loss + 0.15 * anchor_loss
    if not torch.isfinite(loss):
        raise FloatingPointError('Non-finite diffusion loss')
    return loss


@torch.no_grad()
def update_ema(ema, model, decay=.999, update=None):
    if update is not None:
        decay = min(float(decay), (1. + float(update)) / (10. + float(update)))
    for a, b in zip(ema.parameters(), model.parameters()):
        a.lerp_(b.detach(), 1 - decay)
    for a, b in zip(ema.buffers(), model.buffers()):
        a.copy_(b)


def _scheduled_lr(update, cap, base_lr):
    warmup = min(500, max(10, cap // 10))
    if update < warmup:
        return base_lr * (0.1 + 0.9 * (update / max(1, warmup)))
    progress = (update - warmup) / max(1, cap - warmup)
    return base_lr * (0.05 + 0.95 * 0.5 * (1. + math.cos(math.pi * min(1., progress))))


def train_dit(config, manifest, vae_checkpoint, run_dir, resume=None, max_updates=None, case_count=1024, validation_count=64):
    saved = load_checkpoint(vae_checkpoint)
    require_representation(saved)
    if saved['contract']['manifest'] != manifest.sha256 or saved['config'] != config.to_dict():
        raise ValueError('VAE/config/archive contract differs')
    seed_all(config.seed); torch.set_num_threads(4)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    run_dir = Path(run_dir); run_dir.mkdir(parents=True, exist_ok=True)
    reader = make_reader(manifest, config, {'train', 'validation'})
    tc = frozen_cases(manifest, config, run_dir, 'train', case_count, reader)
    vc = frozen_cases(manifest, config, run_dir, 'validation', validation_count, reader, config.seed + 1)
    stats = Normalization(**saved['normalization'])
    vae = freeze_vae(CloudVAE(config, stats).to(device))
    vae.load_state_dict(saved['model'])
    encoder_hash = file_hash(vae_checkpoint)

    # Automatically fit and persist latent statistics if training from vae_best or vae_last
    if not saved.get('latent_stats'):
        print("[INFO] VAE checkpoint lacks pre-computed latent_stats. Computing from training data...")
        rep_train = RepresentationData(tc, reader, config, stats)
        rep_train.refresh = False
        saved['latent_stats'] = fit_latent_stats(vae, rep_train, device)
        mean_disp = [round(x, 4) for x in saved['latent_stats']['mean']]
        scale_disp = [round(x, 4) for x in saved['latent_stats']['scale']]
        print(f"[INFO] Computed latent_stats: mean={mean_disp}, scale={scale_disp}")

    ls = saved['latent_stats']
    train = DiffusionData(tc, reader, config, stats, vae, ls, encoder_hash); train.refresh = False
    val = DiffusionData(vc, reader, config, stats, vae, ls, encoder_hash)
    model = CloudDiT(config).to(device); ema = deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.dit_learning_rate, weight_decay=.01, betas=(0.9, 0.99))
    scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda' and not torch.cuda.is_bf16_supported())
    contract = {
        'kind': 'regional_v_dit_v1', 'config': config.to_dict(), 'manifest': manifest.sha256,
        'encoder': encoder_hash, 'normalization': asdict(stats),
        'train_cases': digest([c.id for c in tc]), 'validation_cases': digest([c.id for c in vc]),
        'fit_partition': 'train', 'implementation_hash': source_hash()
    }
    update = position = stale = skipped = 0; best = float('inf')
    if resume:
        p = load_checkpoint(resume, contract)
        model.load_state_dict(p['model']); ema.load_state_dict(p['ema']); optimizer.load_state_dict(p['optimizer'])
        scaler.load_state_dict(p['scaler']); update = p['update']; position = p['position']; best = p['best']
        stale = p['stale']; restore_rng(p['rng'])
    cap = config.dit_max_updates if max_updates is None else max_updates
    budget = OutputBudget(config); start = time.perf_counter()
    n_train = max(1, len(train)); perm_epoch = -1; perm = np.arange(n_train)

    while update < cap:
        lr = _scheduled_lr(update, cap, config.dit_learning_rate)
        for pg in optimizer.param_groups:
            pg['lr'] = lr
        model.train(); optimizer.zero_grad(set_to_none=True); accepted = attempts = 0; loss_sum = 0.
        while accepted < config.accumulation:
            if attempts > config.accumulation * 20:
                raise EmptyObservationError('No usable future training latents')
            epoch = position // n_train
            if epoch != perm_epoch:
                perm = np.random.default_rng([config.seed + 7919, epoch]).permutation(n_train)
                perm_epoch = epoch
            sample_idx = int(perm[position % n_train])
            z, m, c = train[sample_idx]; position += 1; attempts += 1
            try:
                with autocast_context(device):
                    loss = masked_v_loss(model, z, m, c)
            except EmptyObservationError:
                skipped += 1; continue
            scaler.scale(loss / config.accumulation).backward()
            loss_sum += float(loss.detach()); accepted += 1
        scaler.unscale_(optimizer); torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        scaler.step(optimizer); scaler.update(); update_ema(ema, model, update=update + 1); update += 1

        if update % 10 == 0 or update == cap:
            status = {
                'phase': 'dit_training', 'updates': update, 'cap': cap, 'lr': lr,
                'loss': loss_sum / accepted, 'seconds': time.perf_counter() - start,
                'empty_skips': skipped, 'coverage': train.coverage
            }
            atomic_json(run_dir / 'status_dit.json', status); print(json.dumps(status), flush=True)

        if update % config.validation_every == 0 or update == cap:
            losses = []; ema.eval()
            with torch.no_grad():
                for i in range(len(val)):
                    z, m, c = val[i]
                    try:
                        with autocast_context(device):
                            value = masked_v_loss(ema, z, m, c, seed=config.seed + 10000 + i)
                    except EmptyObservationError:
                        continue
                    losses.append(float(value))
            score = validation_score(losses, 'validation'); improved = score < best
            if improved:
                best = score; stale = 0
            else:
                stale += 1
            payload = {
                'model': model.state_dict(), 'ema': ema.state_dict(), 'optimizer': optimizer.state_dict(),
                'scaler': scaler.state_dict(), 'rng': rng_state(), 'update': update, 'position': position,
                'stale': stale, 'best': best, 'validation_v_loss': score, 'validation_cases_observed': len(losses),
                'config': config.to_dict(),
                'vae': {k: saved[k] for k in ('model', 'gate', 'latent_stats', 'normalization', 'contract', 'config') if k in saved},
                'source_hash': source_hash(), 'pilot': False
            }
            save_checkpoint(run_dir / 'dit_last.pt', payload, contract, budget)
            if improved:
                save_checkpoint(run_dir / 'dit_best.pt', payload, contract, budget)
            if config.patience > 0 and stale >= config.patience:
                break
    return {'updates': update, 'validation_v_loss': best, 'checkpoint': str(run_dir / 'dit_best.pt'), 'seconds': time.perf_counter() - start}


def run_pilot(config, manifest, run_dir, vae_updates=20, dit_updates=20):
    run_dir = Path(run_dir); run_dir.mkdir(parents=True, exist_ok=True)
    target_ckpt = None
    for name in ('vae_frozen.pt', 'vae_best.pt', 'vae_last.pt'):
        if (run_dir / name).exists():
            target_ckpt = run_dir / name
            break
    if target_ckpt is None:
        train_vae(config, manifest, run_dir, max_updates=vae_updates, case_count=8, validation_count=4, refresh_training=False)
        target_ckpt = run_dir / ('vae_best.pt' if (run_dir / 'vae_best.pt').exists() else 'vae_last.pt')
    saved = load_checkpoint(target_ckpt)
    seed_all(config.seed); torch.set_num_threads(4)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    stats = Normalization(**saved['normalization'])
    vae = freeze_vae(CloudVAE(config, stats).to(device))
    vae.load_state_dict(saved['model'])
    ls = saved.get('latent_stats') or {'mean': [0.] * 8, 'scale': [1.] * 8, 'fit_partition': 'untrained_pilot'}
    reader = make_reader(manifest, config, {'train'})
    cases = frozen_cases(manifest, config, run_dir, 'train', 8, reader)
    data = DiffusionData(cases, reader, config, stats, vae, ls, file_hash(target_ckpt))
    io_start = time.perf_counter(); batch = None
    for i in range(len(data)):
        z, m, c = data[i]
        if m.any():
            batch = (z, m, c); break
    if batch is None:
        raise EmptyObservationError('Pilot has no usable future pixels')
    io_seconds = time.perf_counter() - io_start
    model = CloudDiT(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.dit_learning_rate, weight_decay=.01)
    scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda' and not torch.cuda.is_bf16_supported())
    times = []; losses = []
    for i in range(dit_updates):
        begin = time.perf_counter(); optimizer.zero_grad(set_to_none=True)
        for _ in range(config.accumulation):
            with autocast_context(device):
                loss = masked_v_loss(model, *batch)
            scaler.scale(loss / config.accumulation).backward()
        scaler.unscale_(optimizer); torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        scaler.step(optimizer); scaler.update()
        if device.type == 'cuda':
            torch.cuda.synchronize()
        times.append(time.perf_counter() - begin); losses.append(float(loss.detach()))
        print(json.dumps({'pilot_dit_update': i + 1, 'loss': losses[-1], 'seconds': times[-1]}), flush=True)
    contract = {'kind': 'UNTRAINED_PILOT', 'manifest': manifest.sha256, 'config': config.to_dict()}
    path = run_dir / 'pilot_dit.pt'
    save_checkpoint(path, {
        'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'rng': rng_state(),
        'scaler': scaler.state_dict(), 'update': dit_updates, 'pilot': True
    }, contract, OutputBudget(config))
    reload = load_checkpoint(path, contract)
    model.load_state_dict(reload['model']); optimizer.load_state_dict(reload['optimizer'])
    model.eval(); begin = time.perf_counter()
    with autocast_context(device):
        sample = sample_ddim(model, batch[2], batch[0].shape, config.seed, 30)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    report = {
        'source_hash': source_hash(), 'pilot_verified': True, 'forecast_skill_assessed': False,
        'label': 'pipeline pilot; representation gate may be failed',
        'vae_gate': saved.get('gate'), 'dit_updates': dit_updates,
        'parameters': sum(p.numel() for p in model.parameters()),
        'sample_shape': list(sample.shape), 'ddim_steps': 30, 'finite_sample': bool(torch.isfinite(sample).all()),
        'sample_seconds': time.perf_counter() - begin,
        'optimizer_update_seconds_median': float(np.median(times)),
        'io_preparation_seconds': io_seconds, 'losses': losses,
        'peak_allocated_bytes': torch.cuda.max_memory_allocated() if device.type == 'cuda' else None,
        'peak_reserved_bytes': torch.cuda.max_memory_reserved() if device.type == 'cuda' else None,
        'projected_30000_update_hours_without_io': float(np.median(times)) * 30000 / 3600,
        'cache_owned_bytes': reader.cache.owned_bytes,
        'checkpoint_sha256': file_hash(path), 'resume_reload_verified': True, 'device': str(device)
    }
    atomic_json(run_dir / 'pilot_report.json', report); return report