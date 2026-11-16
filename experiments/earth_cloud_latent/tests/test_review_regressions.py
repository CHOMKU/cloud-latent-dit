import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import h5py
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from earthcloud.reliability import commit_training_checkpoint, repair_best_checkpoint, verify_reference_identity, projection_identity, require_projection
from earthcloud.diagnostics import masked_latent_statistics, geographic_mesh, TemporalVariation
from earthcloud.evaluate import write_report


def payload(epoch, value):
    return {'epoch': epoch, 'model': {'w': torch.tensor([value])}, 'best_score': 1/value,
            'validation': {'objective': 1/value}, 'kind': 'test', 'run_signature': 'test',
            'data_fingerprint': 'same-data', 'selection': {'epoch': epoch, 'score': 1/value,
            'validation': {'objective': 1/value}, 'model': {'w': torch.tensor([value])}}}


class ReviewRegressionTests(unittest.TestCase):
    def test_interrupted_best_write_recovers_selected_weights(self):
        from earthcloud import reliability
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            commit_training_checkpoint(root, payload(1, 1.))
            original = reliability.atomic_checkpoint
            def interrupted(path, data):
                if Path(path).name == 'best.pt':
                    raise OSError('simulated interruption after last.pt')
                original(path, data)
            with patch.object(reliability, 'atomic_checkpoint', side_effect=interrupted):
                with self.assertRaises(OSError):
                    commit_training_checkpoint(root, payload(2, 2.))
            saved = torch.load(root/'last.pt', weights_only=True)
            self.assertEqual(saved['epoch'], 2)
            repair_best_checkpoint(root, saved)
            recovered = torch.load(root/'best.pt', weights_only=True)
            torch.testing.assert_close(recovered['model']['w'], torch.tensor([2.]))
            self.assertEqual(recovered['epoch'], 2)

    def test_teacher_change_is_rejected_without_overwriting_reference(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'reference.npz'
            np.savez(p, teacher_sha256=np.array('teacher-a'), data_fingerprint=np.array('data'), reference_sha256=np.array('source'))
            before = p.read_bytes()
            verify_reference_identity(p, 'teacher-a', 'data', 'source')
            with self.assertRaises(ValueError):
                verify_reference_identity(p, 'teacher-b', 'data', 'source')
            self.assertEqual(before, p.read_bytes())

    def test_projection_metadata_change_rejected_with_same_axes(self):
        with tempfile.TemporaryDirectory() as d:
            with h5py.File(Path(d)/'source.h5', 'w') as f:
                p = f.create_dataset('Projection_Information', data=[0])
                p.attrs['grid_mapping_name'] = np.bytes_('mercator')
                for key, value in {'semi_major_axis':6378137.,'semi_minor_axis':6356752.,'standard_parallel':17.75,'longitude_of_projection_origin':77.25,'false_easting':0.,'false_northing':0.}.items():
                    p.attrs[key] = [value]
                original = projection_identity(f)
                require_projection(f, original)
                p.attrs['longitude_of_projection_origin'] = [78.25]
                with self.assertRaises(ValueError):
                    require_projection(f, original)

    def test_collapse_diagnostic_ignores_invalid_border(self):
        z = torch.ones(1, 2, 5, 5)
        mask = torch.zeros(1, 1, 5, 5, dtype=torch.bool)
        mask[:, :, 1:4, 1:4] = True
        z[:, :, 1:4, 1:4] = 0
        stats = masked_latent_statistics(z, mask)
        self.assertEqual(stats['spatial_std_per_channel'], [0., 0.])
        self.assertEqual(stats['collapsed_channels'], 2.)
        self.assertEqual(stats['rms'], 0.)

    def test_nonuniform_latitudes_are_plotted_at_actual_coordinates(self):
        fig, ax = plt.subplots()
        lat, lon = np.array([38., 32., 23., 5.]), np.array([67., 80., 99.])
        mesh = geographic_mesh(ax, lon, lat, np.zeros((4, 3)))
        edges = mesh.get_coordinates()
        np.testing.assert_allclose(edges[1:-1, 0, 1], (lat[:-1]+lat[1:])/2)
        self.assertNotAlmostEqual(edges[2, 0, 1], 24.0)
        plt.close(fig)

    def test_temporal_variation_uses_same_location_and_rejects_gaps(self):
        tracker = TemporalVariation()
        valid = torch.ones(1, 3, 4, dtype=torch.bool)
        tracker.add(torch.zeros(2, 3, 4), valid, '2026-09-10T04:15:00+00:00')
        tracker.add(torch.ones(2, 3, 4), valid, '2026-09-10T04:45:00+00:00')
        tracker.add(torch.ones(2, 3, 4)*20, valid, '2026-09-11T04:45:00+00:00')
        result = tracker.summary()
        self.assertEqual(result['valid_pairs'], 1)
        self.assertAlmostEqual(result['mean_rms_change_per_30min'], 1.)

    def test_smoke_report_is_explicitly_labelled(self):
        with tempfile.TemporaryDirectory() as d:
            results = {'smoke':True,'protocol':'test','excluded_sources':0,'split_counts':{},'models':{},'training_coverage_fraction_32px_cells':.2,'synthetic_probe':{},'unavailable_validation':[]}
            write_report(results, Path(d))
            text = (Path(d)/'RESULTS.md').read_text()
            self.assertIn('SMOKE TEST', text)
            self.assertIn('limited training', text)


if __name__ == '__main__':
    unittest.main()
