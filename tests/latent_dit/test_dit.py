import importlib.util
import unittest
import torch
from cloud_latent_dit.config import Config


class DiTTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('cloud_latent_dit.dit'),'Spatiotemporal transformer required')
        torch.manual_seed(4);torch.set_num_threads(4)
    def test_five_hour_shape_gradients_and_token_count(self):
        from cloud_latent_dit.dit import CloudDiT,ConditionBatch
        cfg=Config(context_pixels=32,target_pixels=16,output_pixels=8,width=48,depth=2,heads=3,attention_window=2)
        model=CloudDiT(cfg);condition=ConditionBatch.empty(1,cfg,'cpu')
        x=torch.randn(1,20,8,4,4);v=model(x,torch.tensor([.5]),condition)
        self.assertEqual(v.shape,x.shape);self.assertTrue(torch.isfinite(v).all());v.square().mean().backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
        self.assertEqual(CloudDiT(Config()).forecast_token_count,5120)
    def test_valid_condition_changes_prediction_and_masked_values_do_not(self):
        from cloud_latent_dit.dit import CloudDiT,ConditionBatch
        cfg=Config(context_pixels=32,target_pixels=16,output_pixels=8,width=48,depth=2,heads=3,attention_window=2)
        model=CloudDiT(cfg).eval();c=ConditionBatch.empty(1,cfg,'cpu');x=torch.randn(1,20,8,4,4);t=torch.tensor([.5])
        a=model(x,t,c);c.local[:]=torch.randn_like(c.local)*30
        torch.testing.assert_close(model(x,t,c),a,atol=0,rtol=0)
        c.local_mask[:]=True;c.present[:]=True;b=model(x,t,c)
        self.assertFalse(torch.allclose(a,b))

if __name__=='__main__':unittest.main()
