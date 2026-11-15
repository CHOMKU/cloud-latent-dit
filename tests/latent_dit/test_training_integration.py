"""Actual tiny VAE training/resume, plus validation-selection regression."""
from pathlib import Path
from datetime import datetime,timezone
import tempfile,unittest
from unittest.mock import patch
import torch
from cloud_latent_dit.config import Config
from cloud_latent_dit.archive import scan_archive
from cloud_latent_dit.train_vae import train_vae
from cloud_latent_dit.checkpoint import load_checkpoint
from tests.latent_dit.fixtures import sequence_files


class TrainingIntegrationTests(unittest.TestCase):
    def fixture(self,root):
        raw=root/'raw';raw.mkdir()
        sequence_files(raw,count=36,size=32)
        sequence_files(raw,start='2026-09-02T00:00:00+00:00',count=36,size=32)
        cfg=Config(raw_root=str(raw),run_root=str(root/'runs'),cache_root=str(root/'cache'),cache_reserve_bytes=0,output_reserve_bytes=0,
                   context_pixels=32,target_pixels=16,output_pixels=8,accumulation=1,validation_every=1,contrastive_weight=0.)
        return cfg,scan_archive(raw,cfg)

    def test_real_vae_resume_reproduces_next_update(self):
        with tempfile.TemporaryDirectory() as d,patch('torch.cuda.is_available',return_value=False):
            root=Path(d);cfg,m=self.fixture(root)
            a=root/'runs/continuous';b=root/'runs/resumed'
            train_vae(cfg,m,a,max_updates=2,case_count=2,validation_count=2)
            train_vae(cfg,m,b,max_updates=1,case_count=2,validation_count=2)
            train_vae(cfg,m,b,resume=b/'vae_last.pt',max_updates=2,case_count=2,validation_count=2)
            x=load_checkpoint(a/'vae_last.pt');y=load_checkpoint(b/'vae_last.pt')
            self.assertEqual(y['update'],2);self.assertEqual(x['position'],y['position'])
            for key,value in x['model'].items():torch.testing.assert_close(value,y['model'][key],rtol=0,atol=0)

    def test_first_passing_representation_is_saved_even_if_mae_is_higher(self):
        with tempfile.TemporaryDirectory() as d,patch('torch.cuda.is_available',return_value=False):
            root=Path(d);cfg,m=self.fixture(root);run=root/'runs/selection'
            gates=[{'passed':False,'status':'failed','mae_k':[.5]*3,'object_recall':.7},
                   {'passed':True,'status':'passed','mae_k':[.6]*3,'object_recall':.95}]
            with patch('cloud_latent_dit.train_vae.validate_vae',side_effect=gates):
                train_vae(cfg,m,run,max_updates=2,case_count=2,validation_count=2)
            self.assertTrue((run/'vae_frozen.pt').exists(),'The best gate-passing candidate must be retained independently of unconstrained MAE')
            self.assertTrue(load_checkpoint(run/'vae_frozen.pt')['gate']['passed'])

if __name__=='__main__':unittest.main()
