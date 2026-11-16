import tempfile
import unittest
from pathlib import Path
import h5py
import numpy as np

from earthcloud.data import parse_source, split_days, read_calibrated, condition_vector, deduplicate


class DataTests(unittest.TestCase):
    def test_source_time_and_sensor(self):
        r = parse_source(Path('3RIMG_05OCT2026_0415_L1C_ASIA_MER_V01R00.h5'))
        self.assertEqual(r['time_utc'], '2026-10-05T04:15:00+00:00')
        self.assertEqual(r['sensor'], '3RIMG')
        with self.assertRaises(ValueError):
            parse_source(Path('unrecognised.h5'))

    def test_whole_days_remain_disjoint_across_sensors(self):
        rows = [{'day': f'2026-07-{d:02d}', 'sensor': sensor, 'time_utc': f'2026-07-{d:02d}T12:00:00+00:00'} for d in range(1, 11) for sensor in ['3RIMG', '3SIMG']]
        splits = split_days(rows)
        days = {k: {r['day'] for r in v} for k, v in splits.items()}
        self.assertEqual([len(days[k]) for k in ['train', 'validation', 'test']], [7, 1, 2])
        self.assertLess(max(days['train']), min(days['validation']))
        self.assertLess(max(days['validation']), min(days['test']))
        self.assertEqual(sum(map(len, splits.values())), 20)
        with self.assertRaises(ValueError):
            split_days(rows[:2])

    def test_duplicate_selection_is_per_sensor(self):
        a = {'sensor': '3RIMG', 'time_utc': '2026-07-01T12:00:00+00:00', 'source': '/raw/3RIMG_v01.h5'}
        b = {**a, 'source': '/raw/3RIMG_v02.h5'}
        c = {**a, 'sensor': '3SIMG', 'source': '/raw/3SIMG_v01.h5'}
        kept, rejected = deduplicate([a, b, c])
        self.assertEqual({r['source'] for r in kept}, {b['source'], c['source']})
        self.assertEqual(len(rejected), 1)

    def test_calibration_masks_counts_and_lut_fill(self):
        with tempfile.TemporaryDirectory() as d:
            with h5py.File(Path(d)/'frame.h5', 'w') as f:
                ds = f.create_dataset('IMG_TIR1', data=np.array([[[0, 1, 2, 1023, 2000]]], np.uint16))
                ds.attrs['_FillValue'] = [1023]
                lut = f.create_dataset('IMG_TIR1_TEMP', data=[280., 295., 999.])
                lut.attrs['_FillValue'] = [999.]
                out = read_calibrated(f, ['IMG_TIR1'], slice(0, 1), slice(0, 5))
                np.testing.assert_array_equal(out[0, 0, :2], [280., 295.])
                self.assertTrue(np.isnan(out[0, 0, 2:]).all())
                with self.assertRaises(ValueError):
                    read_calibrated(f, ['IMG_TIR2'], slice(0, 1), slice(0, 5))

    def test_condition_handles_midnight_and_longitude(self):
        a = condition_vector('2026-07-01T23:59:00+00:00', 21., 81.)
        b = condition_vector('2026-07-02T00:01:00+00:00', 21., 81.)
        self.assertEqual(a.shape, (6,))
        self.assertLess(np.linalg.norm(a[:2]-b[:2]), .02)
        self.assertFalse(np.allclose(a[:2], condition_vector('2026-07-01T23:59:00+00:00', 21., 95.)[:2]))


if __name__ == '__main__':
    unittest.main()
