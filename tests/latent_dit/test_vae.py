import importlib.util
import unittest
import torch
from cloud_latent_dit.config import Config
from cloud_latent_dit.contracts import Normalization


class VAETests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('cloud_latent_dit.vae'),'Conditional VAE must exist')
        from cloud_latent_dit.vae import CloudVAE
        torch.manual_seed(3);torch.set_num_threads(4)
        self.model=CloudVAE(Config(),Normalization())

    def test_shapes_gradients_and_masked_nan(self):
        from cloud_latent_dit.representation_loss import representation_loss
        x=torch.full((2,3,128,128),280.);x[:,:,58:64,58:64]=220
        valid=torch.ones_like(x,dtype=torch.bool);valid[:,:,10:15,10:15]=False;x[~valid]=float('nan')
        bg=torch.full_like(x,290);conf=torch.ones((2,1,128,128));geo=torch.zeros((2,16,128,128))
        p=self.model.encode(x,valid,bg,conf,geo)
        self.assertEqual(p.mean.shape,(2,8,32,32))
        rec=self.model.decode(p.sample(),bg,conf,geo,torch.zeros(2,dtype=torch.long))
        self.assertEqual(rec.shape,x.shape)
        result=representation_loss(rec,x,valid,p,None,{'kl':1e-4})
        self.assertTrue(torch.isfinite(result['loss']))
        result['loss'].backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in self.model.parameters() if p.grad is not None))
        self.assertGreater(float(result['reconstruction']),0)

    def test_receptive_field_excludes_island_and_all_invalid_raises(self):
        from cloud_latent_dit.vae import latent_valid_mask
        from cloud_latent_dit.representation_loss import representation_loss,EmptyObservationError
        v=torch.ones(1,3,64,64,dtype=torch.bool);v[:,:,32,32]=False
        mask=latent_valid_mask(v)
        self.assertFalse(mask[0,0,8,8]);self.assertFalse(mask[0,0,6,8]);self.assertTrue(mask[0,0,0,0])
        x=torch.full((1,3,64,64),float('nan'));b=torch.zeros_like(x);c=torch.zeros(1,1,64,64);g=torch.zeros(1,16,64,64)
        p=self.model.encode(x,torch.zeros_like(v),b,c,g)
        with self.assertRaises(EmptyObservationError):representation_loss(b,x,torch.zeros_like(v),p,None,{})

    def test_wv_does_not_enter_static_baseline_and_prior_has_no_image_input(self):
        x=torch.ones(1,3,32,32)*280;c=torch.ones(1,1,32,32);g=torch.zeros(1,16,32,32)
        b1=self.model.baseline(x,c,g);x[:,2]=150;b2=self.model.baseline(x,c,g)
        torch.testing.assert_close(b1,b2)
        self.assertEqual(self.model.surface_prior(g).shape,(1,2,32,32))

if __name__=='__main__':unittest.main()
