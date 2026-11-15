import importlib.util
import tempfile
import unittest
from datetime import datetime,timedelta,timezone
from pathlib import Path
import numpy as np
import h5py
from cloud_latent_dit.config import Config
from cloud_latent_dit.contracts import ForecastResult,Grid,TargetSlot


class PredictionExportTests(unittest.TestCase):
    def setUp(self):self.assertIsNotNone(importlib.util.find_spec('cloud_latent_dit.predict'),'Causal ensemble inference required')
    def test_black_clear_and_transparent_invalid(self):
        from cloud_latent_dit.export import cloud_rgba
        k=np.array([[290.,220.,np.nan,270.]])
        ref=np.full_like(k,290);confidence=np.array([[1.,1.,1.,.2]])
        rgba=cloud_rgba(k,ref,confidence)
        self.assertTrue((rgba[0,0,:3]==0).all());self.assertEqual(rgba[0,0,3],255)
        self.assertGreater(rgba[0,1,0],200);self.assertEqual(rgba[0,2,3],0);self.assertEqual(rgba[0,3,3],0)
    def test_five_hour_kelvin_round_trip_and_grid_alignment(self):
        from cloud_latent_dit.export import export_site
        p=dict(grid_mapping_name='mercator',standard_parallel=17.75,longitude_of_projection_origin=77.25,
               semi_major_axis=6378137.,semi_minor_axis=6356752.3142,false_easting=0.,false_northing=0.)
        x=633851+(np.arange(128)-63.5)*4000;y=2231691-(np.arange(128)-63.5)*4000
        t=datetime(2026,9,14,0,13,30,tzinfo=timezone.utc)
        targets=tuple(TargetSlot(t-timedelta(minutes=13.5)+timedelta(minutes=15*i),t+timedelta(minutes=15*i),'3R' if i%2 else '3S',None) for i in range(1,21))
        members=np.full((2,20,3,128,128),270.,np.float32);members[1]+=2
        result=ForecastResult(members,t,targets,Grid(x,y,p,'test'),[],[4,5],{'output_pixels':64},np.full((3,128,128),290.),np.ones((1,128,128)))
        with tempfile.TemporaryDirectory() as d:
            paths=export_site(result,Path(d),render=False,config=Config(run_root=d,output_reserve_bytes=0))
            with h5py.File(paths['hdf5'][-1]) as h:
                self.assertEqual(h['BT_K'].shape,(3,64,64));np.testing.assert_allclose(h['BT_K'][:],271)
                np.testing.assert_allclose(h['X'][:],x[32:96])
            with np.load(paths['npz']) as z:self.assertEqual(z['BT_K'].shape,(20,3,64,64))
            self.assertTrue(Path(paths['members']).is_file())

if __name__=='__main__':unittest.main()
