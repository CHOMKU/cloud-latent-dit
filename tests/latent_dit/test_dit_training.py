import importlib.util
import unittest
import torch
from cloud_latent_dit.config import Config


class DiTTrainingTests(unittest.TestCase):
    def setUp(self):self.assertIsNotNone(importlib.util.find_spec('cloud_latent_dit.train_dit'),'Gated diffusion training required')
    def test_failed_gate_rejected_and_validation_selection_only(self):
        from cloud_latent_dit.train_dit import require_representation,validation_score
        from cloud_latent_dit.checkpoint import RepresentationGateError
        with self.assertRaises(RepresentationGateError):require_representation({'gate':{'passed':False},'latent_stats':None})
        with self.assertRaises(ValueError):validation_score([1.,2.],'historical')
        with self.assertRaises(ValueError):validation_score([],'validation')
        self.assertEqual(validation_score([1.,3.],'validation'),2.)
    def test_masked_loss_and_frozen_vae(self):
        from cloud_latent_dit.train_dit import masked_v_loss,freeze_vae
        from cloud_latent_dit.vae import CloudVAE
        from cloud_latent_dit.dit import CloudDiT,ConditionBatch
        from cloud_latent_dit.representation_loss import EmptyObservationError
        cfg=Config(context_pixels=32,target_pixels=16,output_pixels=8,width=48,depth=1,heads=3,attention_window=2)
        vae=freeze_vae(CloudVAE(cfg));before={k:v.clone() for k,v in vae.state_dict().items()}
        model=CloudDiT(cfg);opt=torch.optim.AdamW(model.parameters(),lr=1e-4)
        z=torch.randn(1,20,8,4,4);mask=torch.ones(1,20,1,4,4,dtype=torch.bool);mask[:,:,:,:2]=False
        z[~mask.expand_as(z)]=float('nan');c=ConditionBatch.empty(1,cfg,'cpu')
        loss=masked_v_loss(model,z,mask,c,seed=7);self.assertTrue(torch.isfinite(loss));loss.backward();opt.step()
        for key,value in before.items():self.assertTrue(torch.equal(value,vae.state_dict()[key]))
        self.assertTrue(all(p.grad is None for p in vae.parameters()))
        with self.assertRaises(EmptyObservationError):masked_v_loss(model,z,torch.zeros_like(mask),c)

if __name__=='__main__':unittest.main()
