import hashlib
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch

from earthcloud.data import split_days
from earthcloud.train import run_experiment, load_checkpoint, validate_manifest


def fixture(root):
    rows = []
    yy, xx = np.mgrid[:64, :64]
    for day in range(1, 11):
        x = np.stack([280+8*np.sin(xx/10)+5*np.cos(yy/9)-day, 275+7*np.sin(xx/10)+4*np.cos(yy/9)-day]).astype(np.float16)
        p = root/f'frame{day}.npy'
        np.save(p, x)
        rows.append({'source': str(p), 'cache': str(p), 'time_utc': f'2026-07-{day:02d}T04:15:00+00:00', 'day': f'2026-07-{day:02d}', 'sensor': '3RIMG'})
    for name, records in split_days(rows).items():
        for r in records:
            r['split'] = name
    lat = np.linspace(30, 10, 64)
    lon = np.linspace(70, 95, 64)
    reference = root/'reference.npz'
    v = np.load(root/'frame1.npy')[:, 16:48, 16:48].astype(np.float32)
    np.savez(reference, IMG_TIR1_TEMP=v[0], IMG_TIR2_TEMP=v[1], screened_clear_candidate_mask=np.ones((32, 32), bool), latitude=lat[16:48], longitude=lon[16:48], time_utc=np.array('2026-10-05T04:15:00+00:00'))
    cfg = {'channels': ['IMG_TIR1', 'IMG_TIR2'], 'reference_file': str(reference), 'sensor': '3RIMG', 'tile_size': 32, 'tiles_per_frame': 1, 'batch_size': 2, 'pretrain_epochs': 1, 'split_epochs': 1, 'learning_rate': .001, 'weight_decay': .0001, 'reference_batch': 1, 'validation_frames': 2, 'num_workers': 0, 'loss_weights': {'reference': .25, 'clear': .1, 'separation': .005, 'variance': .01}}
    m = {'fingerprint': 'test-fixture-v1', 'channels': cfg['channels'], 'sensor': '3RIMG', 'records': rows, 'normalization': {'mean': [280., 275.], 'std': [20., 20.], 'source_split': 'train'}, 'grid': {'shape': [64, 64], 'latitude': lat.tolist(), 'longitude': lon.tolist(), 'reference_window': [16, 48, 16, 48]}, 'reference_sha256': hashlib.sha256(reference.read_bytes()).hexdigest(), 'smoke_limited': True}
    return cfg, m


class TrainingTests(unittest.TestCase):
    def test_two_stage_real_optimization_and_resume(self):
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg, manifest = fixture(root)
            result = run_experiment(cfg, manifest, root/'run', seeds=[3], smoke_steps=1, ablation=False, device='cpu')
            self.assertEqual(result['state'], 'trained_smoke')
            base = root/'run'/'seed_3'
            self.assertTrue((base/'reference_latent.npz').exists())
            self.assertTrue((base/'split'/'best.pt').exists())
            model, checkpoint = load_checkpoint(base/'split'/'best.pt', expected_fingerprint=manifest['fingerprint'])
            self.assertEqual(checkpoint['epoch'], 1)
            self.assertTrue(np.isfinite(checkpoint['validation']['objective']))
            with self.assertRaises(ValueError):
                load_checkpoint(base/'split'/'best.pt', expected_fingerprint='wrong-dataset')
            last_before = (base/'split'/'last.pt').read_bytes()
            run_experiment(cfg, manifest, root/'run', seeds=[3], smoke_steps=1, ablation=False, device='cpu')
            self.assertEqual(last_before, (base/'split'/'last.pt').read_bytes())
            x = torch.randn(1, 2, 35, 47)
            with torch.no_grad():
                out = model(x, torch.ones_like(x, dtype=torch.bool), torch.zeros(1, 6), background=True)
            self.assertEqual(out['background'].shape, x.shape)

    def test_normalization_and_overlapping_dates_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg, m = fixture(Path(tmp))
            validate_manifest(m, cfg)
            m['normalization']['source_split'] = 'all'
            with self.assertRaises(ValueError):
                validate_manifest(m, cfg)
            m['normalization']['source_split'] = 'train'
            m['records'][-1]['day'] = m['records'][0]['day']
            with self.assertRaises(ValueError):
                validate_manifest(m, cfg)


if __name__ == '__main__':
    unittest.main()
