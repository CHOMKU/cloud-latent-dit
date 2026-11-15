"""Fresh-process bridge to the preserved three-hour CNN implementation."""
import json,sys
from pathlib import Path


def main():
    request=json.loads(Path(sys.argv[1]).read_text());root=Path(request['legacy_root'])
    sys.path.insert(0,str(root))
    # The legacy environment expects pandas before the other native libraries.
    import pandas
    import numpy as np
    import torch
    from causal_features import enrich,build_features
    from model_selection import load_selected_models
    torch.set_num_threads(2)
    cfg=json.loads((root/'config.json').read_text())
    net,_,selection,deployment=load_selected_models(root,cfg,'cpu','auto')
    if deployment['uses_external_foundation']:
        raise RuntimeError('Selected legacy CNN requires foundation feature construction; this adapter does not silently substitute another model')
    features=build_features(enrich(request['records']),request['issue_utc'],n=64,leads=12)
    with torch.no_grad():
        x=torch.from_numpy(features['x'])[None];base=torch.from_numpy(features['baseline'])[None]
        values=net(x,base);values=base+selection['blend']*(values-base)
    prediction=values[0].numpy()
    prediction=np.where(features['forecast_valid'],prediction,np.nan)
    np.savez_compressed(request['output'],prediction_k=prediction)
    Path(request['output']+'.json').write_text(json.dumps({'deployment':deployment,'feature_metadata':features['meta'],'leads':12,'scope':'site64'}))


if __name__=='__main__':main()
