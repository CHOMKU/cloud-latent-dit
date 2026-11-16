"""Recoverable checkpoint selection and strict source/reference identities."""
import os
from pathlib import Path

import numpy as np
import torch


def atomic_checkpoint(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    torch.save(payload, temporary)
    os.replace(temporary, path)


def selected_state(epoch, score, validation, model):
    return {'epoch': epoch, 'score': score, 'validation': validation,
            'model': {k: v.detach().cpu().clone() for k, v in model.items()}}


def repair_best_checkpoint(stage_dir, saved):
    """The resumable last file also owns the selected weights, avoiding a two-file race."""
    best_path = Path(stage_dir)/'best.pt'
    existing = None
    if best_path.exists():
        try:
            existing = torch.load(best_path, map_location='cpu', weights_only=True)
        except (OSError, EOFError, RuntimeError):
            pass
    selection = saved.get('selection')
    if selection is None:
        # Earlier uninterrupted runs can be verified without changing their weights.
        if saved['validation']['objective'] == saved['best_score']:
            selection = selected_state(saved['epoch'], saved['best_score'], saved['validation'], saved['model'])
        elif existing is not None and existing['validation']['objective'] == saved['best_score'] and existing['data_fingerprint'] == saved['data_fingerprint'] and existing['run_signature'] == saved['run_signature']:
            selection = selected_state(existing['epoch'], saved['best_score'], existing['validation'], existing['model'])
        else:
            raise ValueError('Legacy checkpoint has no recoverable selected weights; do not resume silently')
    matches = existing is not None and all(existing.get(k) == saved.get(k) for k in ['data_fingerprint', 'run_signature', 'teacher_sha256'])
    matches = matches and existing['epoch'] == selection['epoch'] and existing['validation'] == selection['validation']
    if matches:
        matches = existing['model'].keys() == selection['model'].keys() and all(torch.equal(existing['model'][k].cpu(), v.cpu()) for k, v in selection['model'].items())
    if not matches:
        best = {k: v for k, v in saved.items() if k not in ['selection', 'optimizer']}
        best.update(epoch=selection['epoch'], model=selection['model'], validation=selection['validation'], best_score=selection['score'], checkpoint_role='selected_for_inference')
        atomic_checkpoint(best_path, best)
    return selection


def commit_training_checkpoint(stage_dir, payload):
    if 'selection' not in payload:
        raise ValueError('New resumable checkpoints must include selected weights')
    atomic_checkpoint(Path(stage_dir)/'last.pt', payload)
    repair_best_checkpoint(stage_dir, payload)


def verify_reference_identity(path, teacher_sha256, data_fingerprint, reference_sha256):
    path = Path(path)
    if not path.exists():
        return
    expected = {'teacher_sha256': teacher_sha256, 'data_fingerprint': data_fingerprint, 'reference_sha256': reference_sha256}
    with np.load(path, allow_pickle=False) as archive:
        if any(key not in archive or str(archive[key]) != value for key, value in expected.items()):
            raise ValueError('Frozen reference/teacher identity changed; use a new run directory')


def projection_identity(source):
    if 'Projection_Information' not in source:
        raise ValueError('Missing Projection_Information')
    attrs = source['Projection_Information'].attrs
    result = {}
    keys = ['grid_mapping_name', 'semi_major_axis', 'semi_minor_axis', 'standard_parallel', 'longitude_of_projection_origin', 'false_easting', 'false_northing']
    for key in keys:
        if key not in attrs:
            raise ValueError('Missing projection parameter: '+key)
        value = np.asarray(attrs[key]).item()
        result[key] = value.decode('utf-8') if isinstance(value, bytes) else str(value) if key == 'grid_mapping_name' else float(value)
    return result


def require_projection(source, expected):
    if projection_identity(source) != expected:
        raise ValueError('Source projection parameters differ from reference projection')
