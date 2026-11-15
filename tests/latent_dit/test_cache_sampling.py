import importlib.util
import tempfile
import unittest
from pathlib import Path
from dataclasses import replace
import numpy as np
from tests.latent_dit.fixtures import sequence_files
from cloud_latent_dit.archive import scan_archive
from cloud_latent_dit.config import Config


class CacheSamplingTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('cloud_latent_dit.cache'),'Bounded cache is not implemented')
        self.assertIsNotNone(importlib.util.find_spec('cloud_latent_dit.sampling'),'Regional sampler is not implemented')

    def test_owned_quota_and_unowned_preservation(self):
        from cloud_latent_dit.cache import ArtifactCache
        with tempfile.TemporaryDirectory() as d:
            c=ArtifactCache(Path(d)/'cache',max_bytes=24,reserve_bytes=0)
            unowned=c.root/'keep.txt';unowned.write_text('keep')
            first=c.get_or_create({'source':'one','lut':'a'},lambda p:p.write_bytes(b'x'*16))
            last=c.get_or_create({'source':'two','lut':'a'},lambda p:p.write_bytes(b'y'*16))
            self.assertFalse(first.exists());self.assertTrue(last.exists())
            self.assertLessEqual(c.owned_bytes,24);self.assertTrue(unowned.exists())

    def test_changed_contract_and_interrupted_restart(self):
        from cloud_latent_dit.cache import ArtifactCache
        with tempfile.TemporaryDirectory() as d:
            c=ArtifactCache(Path(d)/'cache',max_bytes=1000,reserve_bytes=0)
            a=c.get_or_create({'source':'one','encoder':'a','grid':'g'},lambda p:p.write_bytes(b'good'))
            b=c.get_or_create({'source':'one','encoder':'b','grid':'g'},lambda p:p.write_bytes(b'new'))
            self.assertNotEqual(a,b)
            a.write_bytes(b'x')
            c=ArtifactCache(c.root,1000,0)
            self.assertEqual(c.get_or_create({'source':'one','encoder':'a','grid':'g'},lambda p:p.write_bytes(b'fixed')).read_bytes(),b'fixed')
            def broken(p):
                p.write_bytes(b'partial')
                raise RuntimeError('interrupted')
            with self.assertRaises(RuntimeError):c.get_or_create({'bad':True},broken)
            self.assertEqual(c.get_or_create({'bad':True},lambda p:p.write_bytes(b'whole')).read_bytes(),b'whole')

    def test_cache_key_all_contract_fields_and_reserve_failure(self):
        from cloud_latent_dit.cache import ArtifactCache
        from cloud_latent_dit.contracts import digest
        original={'source':'size:mtime','lut':'a','grid':'a','window':[1,2,3,4],'preprocessing':'a','partition':'train','encoder':'a'}
        for name in original:
            changed=dict(original);changed[name]='different'
            self.assertNotEqual(digest(original),digest(changed))
        with tempfile.TemporaryDirectory() as d:
            c=ArtifactCache(Path(d)/'cache',1000,10**20)
            with self.assertRaises(OSError):c.get_or_create({'x':1},lambda p:p.write_bytes(b'a'))

    def test_coarse_masked_mean_preserves_aspect(self):
        from cloud_latent_dit.cache import masked_resize
        a=np.full((3,8,16),250.,np.float32);m=np.ones_like(a,dtype=bool)
        a[:,:4,:4]=np.nan;m[:,:4,:4]=False
        b,valid=masked_resize(a,m,longest=8)
        self.assertEqual(b.shape,(3,4,8))
        self.assertTrue(np.allclose(b[valid],250))
        self.assertFalse(valid[:,0,0].any())

    def test_regions_cycle_and_reproduce_with_clear_scenes(self):
        from cloud_latent_dit.sampling import RegionalSampler
        with tempfile.TemporaryDirectory() as d:
            sequence_files(d,count=36,size=32)
            cfg=replace(Config(),context_pixels=32,target_pixels=16,output_pixels=8)
            m=scan_archive(Path(d),cfg)
            one=RegionalSampler(m,cfg,seed=7)
            cases=list(one.cases(epoch=0,count=8))
            two=list(RegionalSampler(m,cfg,seed=7).cases(epoch=0,count=8))
            self.assertEqual([c.id for c in cases],[c.id for c in two])
            self.assertEqual(len(one.regions),4)
            self.assertEqual(len({(c.window.y0,c.window.x0) for c in cases}),4)
            self.assertGreater(one.coverage_summary()['coverage_cases'],0)
            self.assertTrue(all(c.partition=='train' for c in cases))
