import importlib.util
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
import h5py
import numpy as np
from cloud_latent_dit.archive import scan_archive, RawReader
from cloud_latent_dit.config import Config
from cloud_latent_dit.contracts import AccessPolicy, CalibratedFrame, Grid, Normalization, TargetSlot, Window
from cloud_latent_dit.sequences import make_case, PastReader
from tests.latent_dit.fixtures import sequence_files


class ContextTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('cloud_latent_dit.context'), 'Causal context assembly must be implemented')

    def test_translation_sensor_and_departure_mask(self):
        from cloud_latent_dit.motion import motion_pair, advect_to_slots
        t=datetime(2026,6,1,1,tzinfo=timezone.utc)
        yy,xx=np.mgrid[:64,:64]
        def frame(cx,time,sensor='3S'):
            a=(290-65*np.exp(-((xx-cx)**2+(yy-32)**2)/45)).astype('f4')
            return CalibratedFrame(np.stack([a,a,a-30]),np.ones((3,64,64),bool),Grid(np.arange(64),np.arange(64),{},'g'),{'sensor':sensor,'mid_utc':time})
        a,b=frame(24,t-timedelta(minutes=30)),frame(27,t)
        motion=motion_pair(a,b,30)
        slots=[TargetSlot(t+timedelta(minutes=30),t+timedelta(minutes=30),'3S',None)]
        pred,valid=advect_to_slots(b,motion,slots)
        weights=np.where(valid[0,0],np.maximum(290-pred[0,0],0),0)
        self.assertGreater(float((weights*xx).sum()/weights.sum()),28.)
        with self.assertRaises(ValueError): motion_pair(a,frame(27,t,'3R'),30)
        motion.rate[:]=10.
        _,outside=advect_to_slots(b,motion,slots)
        self.assertFalse(outside.any())

    def test_inputs_are_causal_finite_and_keep_wv(self):
        from cloud_latent_dit.context import build_inputs
        from cloud_latent_dit.background import BackgroundProvider
        with tempfile.TemporaryDirectory() as d:
            sequence_files(Path(d),count=36,size=32)
            cfg=Config(context_pixels=32,target_pixels=16,output_pixels=8,coarse_pixels=16)
            m=scan_archive(Path(d),cfg)
            c=make_case(m,datetime(2026,6,1,3,13,30,tzinfo=timezone.utc),Window(0,0,32,32),'train',cfg)
            p=PastReader(RawReader(m,AccessPolicy({'train'})),c)
            inputs=build_inputs(c,p,BackgroundProvider(cfg),Normalization(),cfg)
            self.assertEqual(inputs.history_k.shape,(8,3,32,32))
            self.assertEqual(inputs.advection_k.shape,(20,3,16,16))
            self.assertEqual(inputs.input_frame_ids,tuple(p.used_ids))
            self.assertTrue(np.isfinite(inputs.history_k).all())
            self.assertTrue(np.isfinite(inputs.background_k).all())
            self.assertTrue(np.isfinite(inputs.geo).all())
            self.assertTrue((inputs.history_k[inputs.frame_present,2]==250).all())
            by_id={r.id:r for r in m.frames}
            self.assertTrue(all(by_id[k].available_utc<=c.issue_utc for k in inputs.input_frame_ids))

    def test_persistent_cold_reference_is_uncertain(self):
        from cloud_latent_dit.background import BackgroundProvider, cloud_proxy
        with tempfile.TemporaryDirectory() as d:
            sequence_files(Path(d),count=36,size=32)
            for path in Path(d).rglob('*.h5'):
                with h5py.File(path,'r+') as h:h['IMG_TIR1_TEMP'][2]=210.
            cfg=Config(context_pixels=32,target_pixels=16,output_pixels=8)
            m=scan_archive(Path(d),cfg)
            c=make_case(m,datetime(2026,6,1,3,13,30,tzinfo=timezone.utc),Window(0,0,32,32),'train',cfg)
            p=PastReader(RawReader(m,AccessPolicy({'train'})),c)
            bg,confidence=BackgroundProvider(cfg).estimate(c,p)
            self.assertLess(float(confidence.max()),.2)
            self.assertTrue(np.isfinite(bg).all())
            self.assertGreater(float(cloud_proxy(np.array(220.),np.array(290.))),.99)

if __name__=='__main__':unittest.main()
