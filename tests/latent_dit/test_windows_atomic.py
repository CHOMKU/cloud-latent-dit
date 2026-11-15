import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
from cloud_latent_dit.contracts import atomic_json

class AtomicTests(unittest.TestCase):
    def test_transient_windows_sharing_denial_is_retried(self):
        import os
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'state.json';atomic_json(path,{'old':1});replace=os.replace;calls=[]
            def transient(a,b):
                calls.append((a,b))
                if len(calls)<3:raise PermissionError('Simulated antivirus sharing denial')
                return replace(a,b)
            with patch('cloud_latent_dit.contracts.os.replace',side_effect=transient):atomic_json(path,{'new':2})
            self.assertIn('new',path.read_text());self.assertGreaterEqual(len(calls),3)
            self.assertEqual(len(list(Path(d).iterdir())),1)

if __name__=='__main__':unittest.main()
