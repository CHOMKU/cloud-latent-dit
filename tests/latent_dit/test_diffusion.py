import importlib.util
import unittest
import torch


class DiffusionTests(unittest.TestCase):
    def setUp(self):self.assertIsNotNone(importlib.util.find_spec('cloud_latent_dit.diffusion'),'v diffusion must be implemented')
    def test_inverse_including_endpoints(self):
        from cloud_latent_dit.diffusion import alpha_sigma,add_noise,v_target,recover
        torch.manual_seed(9);x=torch.randn(5,2,3,4,4);e=torch.randn_like(x);t=torch.tensor([0.,.1,.5,.9,1.])
        a,s=alpha_sigma(t);torch.testing.assert_close(a*a+s*s,torch.ones_like(a))
        z=add_noise(x,e,t);v=v_target(x,e,t);xr,er=recover(z,v,t)
        torch.testing.assert_close(xr,x);torch.testing.assert_close(er,e)
        with self.assertRaises(ValueError):add_noise(x,e[:1],t)
    def test_seed_and_oracle(self):
        from cloud_latent_dit.diffusion import sample_ddim,alpha_sigma
        shape=(1,20,8,4,4)
        class Zero(torch.nn.Module):
            def forward(self,x,t,c):return torch.zeros_like(x)
        a=sample_ddim(Zero(),None,shape,seed=1,steps=8)
        b=sample_ddim(Zero(),None,shape,seed=1,steps=8)
        c=sample_ddim(Zero(),None,shape,seed=2,steps=8)
        self.assertTrue(torch.equal(a,b));self.assertFalse(torch.equal(a,c))
        target=torch.full(shape,.7)
        class Oracle(torch.nn.Module):
            def forward(self,x,t,c):
                alpha,sigma=alpha_sigma(t);a=alpha.reshape(-1,1,1,1,1);s=sigma.reshape(-1,1,1,1,1)
                return (a*x-target)/s
        out=sample_ddim(Oracle(),None,shape,seed=4,steps=30)
        torch.testing.assert_close(out,target,atol=1e-5,rtol=1e-5)
        with self.assertRaises(ValueError):sample_ddim(Zero(),None,shape,1,steps=0)

if __name__=='__main__':unittest.main()
