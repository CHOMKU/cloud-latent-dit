"""Physical Kelvin products and a separate confidence-aware black-surface view."""
from pathlib import Path
import warnings
import numpy as np
from PIL import Image
from .background import cloud_proxy
from .contracts import atomic_json
from .config import Config
from .checkpoint import OutputBudget


def cloud_rgba(tir1,reference,confidence):
    proxy=cloud_proxy(tir1,reference);known=np.isfinite(tir1)&np.isfinite(reference)&(confidence>=.8)
    # At TIR1 == reference the proxy is sigmoid(-2) = .119. A .20 cutoff
    # therefore makes a confidently clear reference genuinely black.
    level=np.where(proxy<=.2,0,np.rint(np.clip((proxy-.2)/.8,0,1)*255))
    rgb=np.repeat(np.nan_to_num(level)[...,None],3,-1).astype(np.uint8)
    return np.concatenate([rgb,(known.astype(np.uint8)*255)[...,None]],-1)


def export_site(result,out_dir,render=True,config=None):
    from forecast_export import export_forecast
    out=Path(out_dir)
    config=config or Config(**result.provenance.get('output_budget',{}))
    budget=OutputBudget(config)
    n=int(result.provenance.get('output_pixels',64));h,w=result.members_k.shape[-2:];ay=(h-n)//2;ax=(w-n)//2
    members=result.members_k[...,ay:ay+n,ax:ax+n]
    estimated_bytes=members.nbytes+members.shape[1]*2*1024**2+16*1024**2
    if render:estimated_bytes+=members.shape[1]*16*1024**2
    budget.check(out/'export_budget.guard',estimated_bytes)
    out.mkdir(parents=True,exist_ok=True)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        mean=np.nanmean(members,axis=0).astype(np.float32);spread=np.nanstd(members,axis=0).astype(np.float32)
    paths=export_forecast(out,mean,result.grid.x[ax:ax+n],result.grid.y[ay:ay+n],result.grid.projection,result.issue_utc,
        [s.nominal_utc for s in result.targets],[s.sensor for s in result.targets],result.input_records,uncertainty_k=spread,render=render)
    paths['members']=str(out/'ensemble_members.npz')
    np.savez_compressed(paths['members'],BT_K=members,seeds=np.asarray(result.seeds),units=np.asarray('K'))
    provenance={**result.provenance,'seeds':result.seeds,'member_count':len(result.seeds),'output_shape':list(mean.shape),
        'clear_display_rule':'black when reference confidence >=0.8 and thermal proxy <=0.20; unknown/invalid transparent',
        'thermal_proxy':'sigmoid((past_reference_TIR1 - TIR1 - 6K)/3K); not a cloud mask retrieval'}
    atomic_json(out/'latent_provenance.json',provenance)
    if render and result.background_k is not None:
        folder=out/'cloud_only';folder.mkdir(exist_ok=True)
        ref=result.background_k[0,ay:ay+n,ax:ax+n];conf=result.background_confidence[0,ay:ay+n,ax:ax+n]
        for i,field in enumerate(mean):Image.fromarray(cloud_rgba(field[0],ref,conf)).save(folder/f'lead_{i+1:02d}.png')
        paths['cloud_only']=str(folder)
    budget.check(out/'export_budget.guard',0)
    return paths
