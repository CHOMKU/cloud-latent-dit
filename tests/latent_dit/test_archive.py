import importlib.util
import tempfile
import unittest
from pathlib import Path
import h5py
import numpy as np
from tests.latent_dit.fixtures import make_frame


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('cloud_latent_dit'), 'Regional archive feature is not implemented')

    def test_file_specific_lut_and_mask(self):
        from cloud_latent_dit.archive import scan_archive, RawReader
        from cloud_latent_dit.config import Config
        from cloud_latent_dit.contracts import Window, AccessPolicy
        with tempfile.TemporaryDirectory() as d:
            make_frame(Path(d)/'3SIMG_01JUN2026_0000_A.h5',invalid=True)
            manifest=scan_archive(Path(d),Config())
            frame=RawReader(manifest,AccessPolicy({'train'})).read(manifest.frames[0],Window(4,4,4,4))
            self.assertEqual(frame.kelvin.shape,(3,4,4))
            self.assertEqual(float(frame.kelvin[0,3,3]),277.25)
            self.assertEqual(float(frame.kelvin[1,3,3]),250.)
            self.assertFalse(frame.valid[:,0,0].any())
            self.assertTrue(np.isnan(frame.kelvin[:,0,0]).all())

    def test_arbitrary_window_and_padding(self):
        from cloud_latent_dit.archive import scan_archive, RawReader
        from cloud_latent_dit.config import Config
        from cloud_latent_dit.contracts import Window, AccessPolicy
        with tempfile.TemporaryDirectory() as d:
            make_frame(Path(d)/'3SIMG_01JUN2026_0000_A.h5')
            m=scan_archive(Path(d),Config())
            f=RawReader(m,AccessPolicy({'train'})).read(m.frames[0],Window(-2,10,5,5))
            self.assertEqual(f.valid[0].sum(),6)
            self.assertTrue((np.diff(f.grid.x)>0).all())
            self.assertTrue((np.diff(f.grid.y)<0).all())

    def test_grid_and_source_change_reject(self):
        from cloud_latent_dit.archive import scan_archive, RawReader
        from cloud_latent_dit.config import Config
        from cloud_latent_dit.contracts import Window, AccessPolicy
        with tempfile.TemporaryDirectory() as d:
            p=make_frame(Path(d)/'3SIMG_01JUN2026_0000_A.h5')
            m=scan_archive(Path(d),Config())
            with h5py.File(p,'r+') as f:f['X'][0]+=50
            with self.assertRaisesRegex(ValueError,'changed|grid|signature'):
                RawReader(m,AccessPolicy({'train'})).read(m.frames[0],Window(0,0,4,4))

    def test_corrupt_duplicate_and_locked_payload(self):
        from cloud_latent_dit.archive import scan_archive, RawReader
        from cloud_latent_dit.config import Config
        from cloud_latent_dit.contracts import Window, AccessPolicy
        with tempfile.TemporaryDirectory() as d:
            make_frame(Path(d)/'a/3SIMG_01JUN2026_0000_A.h5')
            make_frame(Path(d)/'b/3SIMG_01JUN2026_0000_A.h5')
            make_frame(Path(d)/'3RIMG_05OCT2026_0015_A.h5','2026-10-05T00:15:00+00:00','3R')
            (Path(d)/'3RIMG_01JUN2026_0015_A.h5').write_bytes(b'broken')
            m=scan_archive(Path(d),Config())
            self.assertEqual(len(m.frames),1)
            self.assertEqual(len(m.rejected),3)
            reader=RawReader(m,AccessPolicy({'train','validation','historical'}))
            with self.assertRaises(PermissionError):reader.read(m.frames[0],Window(0,0,4,4))
            self.assertEqual(reader.payload_reads,0)

    def test_manifest_roundtrip_and_missing_channel(self):
        from cloud_latent_dit.archive import scan_archive, save_manifest, load_manifest
        from cloud_latent_dit.config import Config
        with tempfile.TemporaryDirectory() as d:
            p=make_frame(Path(d)/'3SIMG_01JUN2026_0000_A.h5')
            m=scan_archive(Path(d),Config())
            save_manifest(m,Path(d)/'manifest.json')
            self.assertEqual(load_manifest(Path(d)/'manifest.json').sha256,m.sha256)
            with h5py.File(p,'r+') as f:del f['IMG_WV_TEMP']
            m=scan_archive(Path(d),Config())
            self.assertEqual(len(m.frames),0)
            self.assertIn('WV',m.rejected[0]['reason'])
