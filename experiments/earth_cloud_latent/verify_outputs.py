"""Audit completed experiment artifacts and identities without changing model weights."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from earthcloud.data import config_load, atomic_json, digest
from earthcloud.model import latent_support
from earthcloud.reliability import verify_reference_identity
from earthcloud.train import load_checkpoint, validate_manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', default='experiment_v1')
    args = parser.parse_args()
    cfg = config_load()
    root = Path(cfg['runs_dir'])/args.run
    manifest = json.loads((Path(cfg['cache_dir'])/'manifest.json').read_text())
    validate_manifest(manifest, cfg)
    expected = digest({'records': [(r['identity'], r['split']) for r in manifest['records']], 'reference': manifest['reference_sha256'], 'normalization': manifest['normalization'], 'grid': manifest['grid']})
    assert expected == manifest['fingerprint']
    status = json.loads((root/'status.json').read_text())
    report = root/'report'
    metrics = json.loads((report/'metrics.json').read_text())
    assert status['state'] in ['trained', 'trained_smoke']
    assert metrics['data_fingerprint'] == expected == status['data_fingerprint']
    assert bool(metrics['smoke']) == (status['state'] == 'trained_smoke')
    evidence = {'status': 'PASS: implementation artifacts and identities verified; physical separation not established',
                'data_fingerprint': expected, 'reference_sha256': manifest['reference_sha256'],
                'projection_audit': manifest.get('projection_audit'), 'models': {}}
    for seed in status['seeds']:
        seed_dir = root/f'seed_{seed}'
        teacher_hash = hashlib.sha256((seed_dir/'pretrain'/'best.pt').read_bytes()).hexdigest()
        verify_reference_identity(seed_dir/'reference_latent.npz', teacher_hash, expected, manifest['reference_sha256'])
        assert (seed_dir/'reference_latent.npz').exists()
        for stage in ['pretrain', 'split', 'split_no_reference']:
            path = seed_dir/stage/'best.pt'
            if not path.exists():
                continue
            key = f'seed_{seed}/{stage}'
            _, checkpoint = load_checkpoint(path, expected)
            last = torch.load(path.parent/'last.pt', map_location='cpu', weights_only=True)
            assert checkpoint['validation']['objective'] == last['best_score']
            assert checkpoint['epoch'] == metrics['models'][key]['selected_epoch']
            assert metrics['models'][key]['test_frames'] == manifest['split_counts']['test']
            assert checkpoint.get('teacher_sha256') in [None, teacher_hash]
            for name in ['earth', 'cloud']:
                if name in metrics['models'][key]['masked_latent_statistics']:
                    statistics = metrics['models'][key]['masked_latent_statistics'][name]
                    assert len(statistics['spatial_std_per_channel']) == 64
                    assert np.isfinite(statistics['spatial_std_per_channel']).all()
            evidence['models'][key] = {'checkpoint_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                                      'selected_epoch': checkpoint['epoch'], 'frozen_teacher_sha256': teacher_hash,
                                      'teacher_binding': 'checkpoint field' if checkpoint.get('teacher_sha256') else 'verified original frozen-reference archive (first-run checkpoint)'}
    with np.load(report/'india_latents.npz', allow_pickle=False) as arrays:
        assert str(arrays['data_fingerprint']) == expected
        assert str(arrays['checkpoint_sha256']) == evidence['models'][f'seed_{status["seeds"][0]}/split']['checkpoint_sha256']
        np.testing.assert_array_equal(arrays['latitude'], manifest['grid']['latitude'])
        np.testing.assert_array_equal(arrays['longitude'], manifest['grid']['longitude'])
        shape = tuple(manifest['grid']['shape'])
        assert arrays['input_K'].shape == (2, *shape)
        assert arrays['earth_latent'].shape == arrays['cloud_latent'].shape == (64, (shape[0]+7)//8, (shape[1]+7)//8)
        support = latent_support(torch.from_numpy(arrays['valid_input_mask'])[None])[0, 0].numpy()
        np.testing.assert_array_equal(support, arrays['valid_latent_mask'])
        for name in ['reconstruction_K', 'background_estimate_K']:
            assert np.isfinite(arrays[name][arrays['valid_input_mask']]).all()
            assert np.isnan(arrays[name][~arrays['valid_input_mask']]).all()
        assert np.isfinite(arrays['earth_latent']).all() and np.isfinite(arrays['cloud_latent']).all()
        evidence['india_array_shape'] = list(shape)
        evidence['latent_array_shape'] = list(arrays['earth_latent'].shape)
        evidence['valid_latent_cells'] = int(support.sum())
    atomic_json(report/'verification.json', evidence)
    print(json.dumps(evidence, indent=2))


if __name__ == '__main__':
    main()
