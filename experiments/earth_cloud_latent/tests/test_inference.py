import unittest
import numpy as np
import torch
from earthcloud.model import Autoencoder, SplitAutoencoder
from earthcloud.inference import predict_arrays


class InferenceTests(unittest.TestCase):
    def test_geolocation_masks_and_background_output(self):
        torch.set_num_threads(2)
        model = SplitAutoencoder.from_teacher(Autoencoder())
        values = np.full((2, 35, 47), 290., np.float32)
        values[:, 12, 19] = np.nan
        lat, lon = np.linspace(23, 20, 35), np.linspace(79, 84, 47)
        metadata = {'normalization': {'mean': [270., 265.], 'std': [25., 24.]}, 'kind': 'split'}
        r = predict_arrays(model, metadata, values, lat, lon, '2026-09-10T04:15:00+00:00', 'cpu')
        self.assertEqual(r['reconstruction_K'].shape, values.shape)
        self.assertEqual(r['background_estimate_K'].shape, values.shape)
        self.assertTrue(np.isnan(r['reconstruction_K'][:, 12, 19]).all())
        self.assertEqual(r['earth_latent'].shape, (64, 5, 6))
        self.assertEqual(r['cloud_latent'].shape, (64, 5, 6))
        np.testing.assert_array_equal(r['latent_latitude'], lat[::8])
        np.testing.assert_array_equal(r['latent_longitude'], lon[::8])
        self.assertTrue(np.isfinite(r['reconstruction_K'][:, 15, 20]).all())
        with self.assertRaises(ValueError):
            predict_arrays(model, metadata, values, lat[:-1], lon, '2026-09-10T04:15:00+00:00', 'cpu')


if __name__ == '__main__':
    unittest.main()
