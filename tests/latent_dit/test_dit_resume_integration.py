"""Exact trainer resume with synthetic representation weights, not a skill test."""
from pathlib import Path
from dataclasses import asdict
import tempfile,unittest
from unittest.mock import patch
import torch
from cloud_latent_dit.config import Config
from cloud_latent_dit.archive import scan_archive
from cloud_latent_dit.contracts import Normalization
from cloud_latent_dit.vae import CloudVAE
from cloud_latent_dit.train_dit import train_dit
from cloud_latent_dit.checkpoint import save_checkpoint,load_checkpoint,source_hash
from tests.latent_dit.fixtures import sequence_files

class DiTResumeIntegrationTests(unittest.TestCase):
    def test_actual_dit_trainer_resume_reproduces_weights_and_ema(self):
        with tempfile.TemporaryDirectory() as d,patch('torch.cuda.is_available',return_value=False):
            root=Path(d);raw=root/'raw';raw.mkdir()
            sequence_files(raw,count=36,size=32);sequence_files(raw,start='2026-09-02T00:00:00+00:00',count=36,size=32)
            cfg=Config(raw_root=str(raw),run_root=str(root/'runs'),cache_root=str(root/'cache'),cache_reserve_bytes=0,output_reserve_bytes=0,
                context_pixels=32,target_pixels=16,output_pixels=8,coarse_pixels=16,accumulation=1,validation_every=1,width=24,depth=1,heads=3,attention_window=2)
            manifest=scan_archive(raw,cfg);stats=Normalization(fit_partition='train',manifest_hash=manifest.sha256);vae=CloudVAE(cfg,stats)
            frozen=root/'representation.pt'
            save_checkpoint(frozen,{'model':vae.state_dict(),'config':cfg.to_dict(),'normalization':asdict(stats),
                'gate':{'passed':True,'synthetic_fixture_only':True},'latent_stats':{'mean':[0.]*8,'scale':[1.]*8,'fit_partition':'train'}},
                {'manifest':manifest.sha256,'implementation_hash':source_hash()})
            a=root/'runs/continuous';b=root/'runs/resume'
            train_dit(cfg,manifest,frozen,a,max_updates=2,case_count=2,validation_count=2)
            train_dit(cfg,manifest,frozen,b,max_updates=1,case_count=2,validation_count=2)
            train_dit(cfg,manifest,frozen,b,resume=b/'dit_last.pt',max_updates=2,case_count=2,validation_count=2)
            x=load_checkpoint(a/'dit_last.pt');y=load_checkpoint(b/'dit_last.pt')
            self.assertEqual(x['position'],y['position']);self.assertEqual(y['update'],2)
            for group in ('model','ema'):
                for key,value in x[group].items():torch.testing.assert_close(value,y[group][key],rtol=0,atol=0)

if __name__=='__main__':unittest.main()
