import importlib.util
import unittest
import numpy as np


class EvaluationTests(unittest.TestCase):
    def setUp(self):self.assertIsNotNone(importlib.util.find_spec('cloud_latent_dit.metrics'),'Independent forecast metrics required')
    def test_hand_calculable_scores_and_truth_counts(self):
        from cloud_latent_dit.metrics import score_fields
        members=np.stack([np.full((1,3,2,2),240.),np.full((1,3,2,2),250.)])
        truth=np.full((1,3,2,2),243.);valid=np.ones_like(truth,bool);adv=np.full_like(truth,250.)
        a=score_fields(members,truth,valid,adv,np.ones_like(valid),{})
        b=score_fields(members,truth,valid,adv,np.zeros_like(valid),{})
        self.assertEqual(a['count'],b['count']);self.assertEqual(a['count'],12)
        self.assertAlmostEqual(a['fields'][0]['mae_k'],2.)
        self.assertAlmostEqual(a['fields'][0]['rmse_k'],2.)
        self.assertAlmostEqual(a['fields'][0]['crps_k'],2.5)
        self.assertAlmostEqual(a['events'][0]['brier'],.25)
        empty=score_fields(members,truth,np.zeros_like(valid),adv,np.ones_like(valid),{})
        self.assertEqual(empty['count'],0);self.assertIsNone(empty['fields'][0]['mae_k'])
    def test_entering_cloud_is_not_new_formation(self):
        from cloud_latent_dit.metrics import score_fields
        truth=np.full((1,3,8,8),280.);truth[:,:,3:5,3:5]=230
        valid=np.ones_like(truth,bool);members=np.stack([truth,truth])
        entered=score_fields(members,truth,valid,truth,np.ones_like(valid),{})
        formed=score_fields(members,truth,valid,np.full_like(truth,280),np.ones_like(valid),{})
        self.assertEqual(entered['initiation'][0]['observed_event_pixels'],0)
        self.assertEqual(formed['initiation'][0]['observed_event_pixels'],4)
    def test_calibration_requires_validation_and_two_classes(self):
        from cloud_latent_dit.metrics import fit_event_calibrator,apply_calibrator
        p=np.array([.1,.4,.6,.9]);e=np.array([0,0,1,1]);v=np.ones(4,bool)
        with self.assertRaises(ValueError):fit_event_calibrator(p,e,v,'historical')
        c=fit_event_calibrator(p,e,v,'validation');out=apply_calibrator(p,c)
        self.assertTrue((np.diff(out)>=0).all())
        self.assertEqual(fit_event_calibrator(p,np.zeros(4),v,'validation')['status'],'unassessed_single_class')

if __name__=='__main__':unittest.main()
