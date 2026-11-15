from datetime import datetime,timedelta,timezone
from pathlib import Path
import hashlib,json,os,tempfile,unittest
from unittest.mock import patch
import h5py,numpy as np
from cloud_latent_dit.config import Config
from cloud_latent_dit.contracts import AccessPolicy,CalibratedFrame,Grid,Normalization,TargetSlot,Window,atomic_json,digest
from cloud_latent_dit.archive import scan_archive
from cloud_latent_dit.sequences import make_case
from cloud_latent_dit.learning_data import make_reader,RepresentationData,frozen_cases
from tests.latent_dit.fixtures import sequence_files


class ReviewRegressionTests(unittest.TestCase):
    def test_nonfinite_reconstruction_cannot_hide_truth_objects(self):
        from cloud_latent_dit.train_vae import reconstruction_gate
        truth=np.full((1,3,32,32),280.);truth[:,:,2:4,2:4]=230;truth[:,:,15:19,15:19]=230
        pred=truth.copy();pred[:,:,15:19,15:19]=np.nan
        gate=reconstruction_gate(pred,truth,np.ones_like(truth,bool))
        self.assertFalse(gate['passed']);self.assertEqual(gate['object_count'],2)
        self.assertEqual(gate['channel_counts'],[1024]*3)

    def test_cached_example_rejects_modified_dependency(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);raw=root/'raw';raw.mkdir();sequence_files(raw,count=36,size=32)
            cfg=Config(cache_root=str(root/'cache'),cache_reserve_bytes=0,context_pixels=32,target_pixels=16,output_pixels=8)
            m=scan_archive(raw,cfg);c=make_case(m,datetime(2026,6,1,3,13,30,tzinfo=timezone.utc),Window(0,0,32,32),'train',cfg)
            data=RepresentationData([c],make_reader(m,cfg,{'train'}),cfg,Normalization())
            self.assertTrue(np.isfinite(data[0]['kelvin']).all())
            path=c.history[-1].source
            with h5py.File(path,'r+') as f:f['IMG_TIR1_TEMP'][2]=279
            os.utime(path,(path.stat().st_atime,path.stat().st_mtime+10))
            with self.assertRaisesRegex(ValueError,'[Ss]ource|signature'):data[0]

    def test_implementation_contract_is_enforced(self):
        from cloud_latent_dit.checkpoint import save_checkpoint,load_checkpoint,CheckpointContractError
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'model.pt';save_checkpoint(p,{'update':1},{'implementation_hash':'obsolete'})
            with self.assertRaises(CheckpointContractError):load_checkpoint(p)

    def test_low_advection_confidence_remains_uncertain(self):
        from cloud_latent_dit.motion import MotionFields,advect_to_slots
        from cloud_latent_dit.metrics import score_fields
        t=datetime(2026,6,1,tzinfo=timezone.utc);field=np.full((3,8,8),280.,np.float32)
        frame=CalibratedFrame(field,np.ones_like(field,bool),Grid(np.arange(8),np.arange(8),{},'g'),{'sensor':'3S','mid_utc':t})
        motion=MotionFields(np.zeros((2,2,8,8),np.float32),np.full((2,8,8),.11,np.float32),np.zeros((2,8,8)),np.zeros((2,8,8)))
        slot=TargetSlot(t+timedelta(minutes=15),t+timedelta(minutes=15),'3S',None)
        adv,valid,confidence=advect_to_slots(frame,motion,[slot],return_confidence=True)
        truth=field[None].copy();truth[:,:,3:5,3:5]=230
        score=score_fields(np.stack([truth,truth]),truth,np.ones_like(truth,bool),adv,confidence,{})
        self.assertEqual(score['initiation'][0]['confident_comparison_pixels'],0)
        self.assertEqual(score['initiation'][0]['observed_event_pixels'],0)
        self.assertEqual(score['count'],192)

    def test_cache_recovers_committed_transaction_and_preserves_unowned_file(self):
        from cloud_latent_dit.cache import ArtifactCache
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);cache=ArtifactCache(root,1000,0);code=digest({'key':1});dest=root/(code+'.bin');dest.write_bytes(b'complete')
            owner=json.loads((root/'owner.json').read_text())['uuid'];(root/'unrelated.txt').write_text('keep')
            atomic_json(root/'txn-recovery.json',{'owner':owner,'code':code,'temporary':code+'.dead.tmp','destination':dest.name,'phase':'ready',
                'bytes':8,'sha256':hashlib.sha256(b'complete').hexdigest()})
            recovered=ArtifactCache(root,1000,0)
            self.assertIn(code,recovered.entries);self.assertEqual(recovered.owned_bytes,8)
            self.assertEqual((root/'unrelated.txt').read_text(),'keep')

    def test_site_scores_crop_sixty_four_and_limit_legacy_leads(self):
        from cloud_latent_dit.evaluate import score_site_fields
        truth=np.full((20,3,128,128),280.);members=truth[None].copy();members[:,:,:,:32]+=100
        score=score_site_fields(members,truth,np.ones_like(truth,bool),truth,np.ones_like(truth),{},legacy=np.full((12,3,64,64),281.))
        self.assertEqual(score['diffusion']['count'],20*3*64*64)
        self.assertEqual(score['diffusion']['fields'][0]['mae_k'],0)
        self.assertEqual(score['legacy_cnn']['count'],12*3*64*64)
        self.assertEqual(len(score['legacy_cnn']['fields']),36)

    def test_cli_forwards_receipt(self):
        from cloud_latent_dit.__main__ import main
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);raw=root/'raw';raw.mkdir();sequence_files(raw,count=36,size=32)
            cfg=Config(run_root=str(root/'runs'));m=scan_archive(raw,cfg)
            args=['cloud_latent_dit','predict','--checkpoint','model.pt','--issue','2026-06-01T03:13:30+00:00','--freeze-receipt','receipt.json']
            with patch('sys.argv',args),patch('cloud_latent_dit.__main__.Config.load',return_value=cfg),patch('cloud_latent_dit.__main__.load_manifest',return_value=m),patch('cloud_latent_dit.predict.forecast') as predict,patch('cloud_latent_dit.export.export_site',return_value={}):main()
            self.assertEqual(predict.call_args.kwargs.get('freeze_receipt'),'receipt.json')

    def test_changed_frozen_case_request_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);raw=root/'raw';raw.mkdir();sequence_files(raw,count=36,size=32)
            cfg=Config(run_root=str(root/'runs'),cache_root=str(root/'cache'),cache_reserve_bytes=0,context_pixels=32,target_pixels=16,output_pixels=8)
            m=scan_archive(raw,cfg);reader=make_reader(m,cfg,{'validation','train'})
            frozen_cases(m,cfg,root/'run','train',2,reader,seed=7)
            with self.assertRaises(ValueError):frozen_cases(m,cfg,root/'run','train',3,reader,seed=7)
            with self.assertRaises(ValueError):frozen_cases(m,cfg,root/'run','train',2,reader,seed=8)

if __name__=='__main__':unittest.main()
