import tempfile,unittest
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
from cloud_latent_dit.config import Config
from cloud_latent_dit.archive import scan_archive
from cloud_latent_dit.learning_data import make_reader,frozen_cases,RepresentationData
from cloud_latent_dit.contracts import Normalization,ForecastResult,Grid,TargetSlot
from tests.latent_dit.fixtures import sequence_files


class StreamingBudgetTests(unittest.TestCase):
    def test_training_epochs_draw_new_sequences_reproducibly(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);raw=root/'raw';raw.mkdir();sequence_files(raw,count=60,size=32)
            cfg=Config(cache_root=str(root/'cache'),cache_reserve_bytes=0,context_pixels=32,target_pixels=16,output_pixels=8)
            m=scan_archive(raw,cfg);reader=make_reader(m,cfg,{'train'})
            cases=frozen_cases(m,cfg,root/'run','train',8,reader)
            a=RepresentationData(cases,reader,cfg,Normalization());b=RepresentationData(cases,reader,cfg,Normalization())
            self.assertTrue(hasattr(a,'case_at'),'Training data must expose deterministic refreshed epochs')
            first=[a.case_at(i).id for i in range(8)];second=[a.case_at(i+8).id for i in range(8)]
            repeat=[b.case_at(i+8).id for i in range(8)]
            self.assertNotEqual(first,second);self.assertEqual(second,repeat)

    def test_export_rejects_quota_before_writing(self):
        from cloud_latent_dit.export import export_site
        with tempfile.TemporaryDirectory() as d:
            cfg=Config(run_root=d,output_max_bytes=10,output_reserve_bytes=0)
            issue=datetime(2026,6,1,tzinfo=timezone.utc)
            result=ForecastResult(np.ones((4,20,3,128,128),np.float32)*280,issue,(),Grid(np.arange(128),np.arange(128),{},'g'),[],[1,2,3,4],{'output_pixels':64})
            with self.assertRaises(OSError):export_site(result,Path(d)/'forecast',render=False,config=cfg)
            self.assertFalse((Path(d)/'forecast/hdf5').exists())

if __name__=='__main__':unittest.main()
