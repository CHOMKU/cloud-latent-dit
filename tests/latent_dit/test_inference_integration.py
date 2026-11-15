"""End-to-end software test with synthetic weights; not a representation gate claim."""
from dataclasses import asdict
from datetime import datetime,timezone
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
from cloud_latent_dit.config import Config
from cloud_latent_dit.contracts import Normalization,Window
from cloud_latent_dit.archive import scan_archive
from cloud_latent_dit.cache import CachedReader
from cloud_latent_dit.vae import CloudVAE
from cloud_latent_dit.dit import CloudDiT
from cloud_latent_dit.checkpoint import save_checkpoint
from cloud_latent_dit.predict import forecast
from cloud_latent_dit.export import export_site
from tests.latent_dit.fixtures import sequence_files


class InferenceIntegrationTests(unittest.TestCase):
    def test_real_forward_path_never_reads_future_and_exports_twenty_leads(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);raw=root/'raw';raw.mkdir();sequence_files(raw,count=36,size=32)
            cfg=Config(raw_root=str(raw),cache_root=str(root/'cache'),run_root=str(root/'runs'),cache_reserve_bytes=0,output_reserve_bytes=0,
                context_pixels=32,target_pixels=16,output_pixels=8,coarse_pixels=16,width=24,depth=1,heads=3,attention_window=2)
            manifest=scan_archive(raw,cfg);stats=Normalization(fit_partition='train',manifest_hash=manifest.sha256)
            vae=CloudVAE(cfg,stats);dit=CloudDiT(cfg);contract={'kind':'regional_v_dit_v1','manifest':manifest.sha256}
            payload={'config':cfg.to_dict(),'ema':dit.state_dict(),'pilot':False,'update':1,
                'vae':{'model':vae.state_dict(),'normalization':asdict(stats),'gate':{'passed':True,'synthetic_test_only':True},
                       'latent_stats':{'mean':[0.]*8,'scale':[1.]*8},'config':cfg.to_dict()}}
            path=root/'test.pt';save_checkpoint(path,payload,contract)
            issue=datetime(2026,6,1,3,13,30,tzinfo=timezone.utc);reads=[];original=CachedReader.read
            def guarded(reader,ref,window):
                self.assertLessEqual(ref.available_utc,issue);reads.append(ref.id)
                return original(reader,ref,window)
            with patch.object(CachedReader,'read',guarded):
                result=forecast(path,manifest,issue,Window(0,0,32,32),members=4,seed=31)
            self.assertEqual(result.members_k.shape,(4,20,3,16,16));self.assertEqual(result.seeds,[31,32,33,34])
            self.assertEqual((result.targets[-1].estimated_mid_utc-issue).total_seconds(),18000)
            self.assertTrue(reads);self.assertEqual(set(reads),{r['id'] for r in result.input_records})
            paths=export_site(result,root/'runs/product',render=False,config=cfg)
            with np.load(paths['npz']) as z:self.assertEqual(z['BT_K'].shape,(20,3,8,8))

if __name__=='__main__':unittest.main()
