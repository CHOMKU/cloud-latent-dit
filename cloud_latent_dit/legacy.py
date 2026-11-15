"""Adapter preserves the existing CNN and its first-three-hour forecast contract."""
from pathlib import Path
import json,subprocess,sys,tempfile
import numpy as np
from .sequences import PastReader


def forecast_legacy(case,reader,legacy_root='D:/cloud_final'):
    records=[];past=PastReader(reader,case)
    for ref in case.history:
        # PastReader always checks availability, including already cached crops.
        frame=past.read(ref,case.window)
        key={'kind':'legacy_site_window_v1','source':str(ref.source),'signature':ref.signature,
             'grid':ref.grid_sha256,'window':vars(case.window),'partition':ref.partition}
        def write(path,values=frame.kelvin):
            with path.open('wb') as f:np.save(f,values.astype(np.float16),allow_pickle=False)
        path=reader.cache.get_or_create(key,write)
        records.append({'path':str(ref.source),'cache_path':str(path),'sensor':ref.sensor,
            **{k:getattr(ref,k).isoformat() for k in ('nominal_utc','start_utc','end_utc','mid_utc','available_utc')}})
    with tempfile.TemporaryDirectory(prefix='cloud-legacy-comparison-') as d:
        request=Path(d)/'request.json';output=Path(d)/'prediction.npz'
        request.write_text(json.dumps({'legacy_root':str(legacy_root),'records':records,'issue_utc':case.issue_utc.isoformat(),'output':str(output)}))
        result=subprocess.run([sys.executable,'-B',str(Path(__file__).with_name('legacy_worker.py')),str(request)],capture_output=True,text=True)
        if result.returncode:raise RuntimeError('Legacy comparison failed: '+result.stderr[-2500:])
        with np.load(output) as z:prediction=z['prediction_k'].copy()
        return prediction,json.loads(Path(str(output)+'.json').read_text())
