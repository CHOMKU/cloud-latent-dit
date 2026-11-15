import importlib.util
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch


class RepresentationTrainingTests(unittest.TestCase):
    def setUp(self):self.assertIsNotNone(importlib.util.find_spec('cloud_latent_dit.checkpoint'),'Resumable checkpoint contracts required')
    def test_resume_and_changed_normalization(self):
        from cloud_latent_dit.checkpoint import save_checkpoint,load_checkpoint,rng_state,restore_rng,CheckpointContractError
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'test.pt';torch.manual_seed(8)
            model=torch.nn.Linear(2,1);opt=torch.optim.AdamW(model.parameters(),lr=.01)
            x=torch.ones(3,2)
            def step():
                opt.zero_grad();loss=(model(x)+torch.randn(3,1)).square().mean();loss.backward();opt.step()
            step();contract={'fit_partition':'train','normalization':[270,35]}
            save_checkpoint(path,{'model':model.state_dict(),'optimizer':opt.state_dict(),'rng':rng_state(),'update':1},contract)
            step();expected={k:v.clone() for k,v in model.state_dict().items()}
            payload=load_checkpoint(path,contract);model.load_state_dict(payload['model']);opt.load_state_dict(payload['optimizer']);restore_rng(payload['rng']);step()
            self.assertEqual(payload['update']+1,2)
            for key,val in expected.items():torch.testing.assert_close(val,model.state_dict()[key],rtol=0,atol=0)
            with self.assertRaises(CheckpointContractError):load_checkpoint(path,{'fit_partition':'train','normalization':[271,35]})

    def test_gate_mae_objects_and_unassessed(self):
        from cloud_latent_dit.train_vae import reconstruction_gate
        truth=np.full((1,3,32,32),280.,np.float32);truth[:,:,10:14,10:14]=230
        valid=np.ones_like(truth,bool)
        self.assertTrue(reconstruction_gate(truth,truth,valid)['passed'])
        self.assertFalse(reconstruction_gate(truth+1.1,truth,valid)['passed'])
        missing=truth.copy();missing[:,:,10:14,10:14]=280
        result=reconstruction_gate(missing,truth,valid)
        self.assertFalse(result['passed']);self.assertLess(result['object_recall'],.9)
        no_cloud=np.ones_like(truth)*280
        self.assertEqual(reconstruction_gate(no_cloud,no_cloud,valid)['status'],'unassessed')
        self.assertFalse(reconstruction_gate(truth,truth,np.zeros_like(valid))['passed'])

if __name__=='__main__':unittest.main()
