import importlib.util,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from cloud_latent_dit.config import Config
from cloud_latent_dit.contracts import Manifest

class ResearchRunnerTests(unittest.TestCase):
    def test_failed_representation_stops_before_diffusion(self):
        self.assertIsNotNone(importlib.util.find_spec('cloud_latent_dit.research'),'Sequential research runner required')
        from cloud_latent_dit.research import run_research
        with tempfile.TemporaryDirectory() as d:
            cfg=Config(run_root=d)
            with patch('cloud_latent_dit.research.train_vae',return_value={'updates':20,'gate':{'passed':False}}),patch('cloud_latent_dit.research.train_dit') as dit:
                result=run_research(cfg,Manifest([],{},[],sha256='test'),Path(d)/'run',8,4,comparisons=False)
            dit.assert_not_called();self.assertEqual(result['training_state'],'representation_improvement_required')
            self.assertFalse(result['evaluation_frozen']);self.assertFalse(result['forecast_skill_assessed'])

if __name__=='__main__':unittest.main()
