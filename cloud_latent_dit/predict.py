"""Causal, joint five-hour ensemble inference; never reads future payloads."""
from dataclasses import replace
import numpy as np
import torch
from .config import Config
from .contracts import ForecastResult,Grid,Normalization
from .archive import partition_of
from .checkpoint import load_checkpoint,file_hash
from .learning_data import make_reader
from .sequences import make_case,PastReader
from .background import BackgroundProvider
from .context import build_inputs
from .vae import CloudVAE
from .dit import CloudDiT,encode_condition
from .train_dit import require_representation,freeze_vae
from .diffusion import sample_ddim
from .train_vae import autocast_context


@torch.no_grad()
def generate_members(vae,denoiser,inputs,stats,latent_stats,config,members,seed):
    if not 1<=members<=64:raise ValueError('Ensemble size must be in [1,64]')
    device=next(vae.parameters()).device;vae.eval();denoiser.eval()
    condition=encode_condition(inputs,vae,stats,latent_stats);n=config.target_pixels;a=(config.context_pixels-n)//2
    cv=lambda x:torch.as_tensor(x,device=device).unsqueeze(0)
    bg=cv(inputs.background_k[...,a:a+n,a:a+n]);conf=cv(inputs.background_confidence[...,a:a+n,a:a+n]);geo=cv(inputs.geo[...,a:a+n,a:a+n])
    mean=torch.tensor(latent_stats['mean'],device=device).view(1,1,8,1,1)
    scale=torch.tensor(latent_stats['scale'],device=device).view(1,1,8,1,1)
    sequences=[]
    for member in range(members):
        with autocast_context(device):
            z=sample_ddim(denoiser,condition,(1,config.leads,8,n//4,n//4),seed+member,30)*scale+mean
            frames=[]
            for i in range(config.leads):
                decoded=vae.decode(z[:,i],bg,conf,geo,condition.target_sensors[:,i]).float()
                decoded=torch.nan_to_num(decoded,nan=270.,posinf=345.,neginf=160.).clamp(150.,350.)
                frames.append(decoded.cpu().numpy()[0])
        sequences.append(np.stack(frames))
    return np.stack(sequences)


def forecast(checkpoint,manifest,issue_utc,window,members=16,seed=42,freeze_receipt=None,strict_evaluation=False):
    saved=load_checkpoint(checkpoint)
    if saved.get('pilot') or saved['contract']['kind']!='regional_v_dit_v1':raise ValueError('Pilot checkpoints cannot produce an operational forecast')
    require_representation(saved['vae'])
    if saved['contract']['manifest']!=manifest.sha256:raise ValueError('Forecast archive manifest differs from the frozen training contract')
    config=Config(**saved['config']);partition=partition_of(issue_utc)
    case=make_case(manifest,issue_utc,window,partition,config if strict_evaluation else replace(config,strict_partitions=False))
    receipt_hash=None
    if partition=='later' or any(r.partition=='later' for r in case.history):
        if not freeze_receipt:raise PermissionError('Later-date payload requires the frozen evaluation receipt')
        from .evaluate import verify_receipt
        receipt_hash=verify_receipt(freeze_receipt,checkpoint,manifest,members,seed)
    reader=make_reader(manifest,config,{r.partition for r in case.history},receipt_hash)
    past=PastReader(reader,case,strict=strict_evaluation);stats=Normalization(**saved['vae']['normalization'])
    inputs=build_inputs(case,past,BackgroundProvider(config,stats),stats,config)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');torch.set_num_threads(4)
    vae=freeze_vae(CloudVAE(config,stats).to(device));vae.load_state_dict(saved['vae']['model'])
    model=CloudDiT(config).to(device);model.load_state_dict(saved['ema']);model.eval()
    values=generate_members(vae,model,inputs,stats,saved['vae']['latent_stats'],config,members,seed)
    source=manifest.grids[case.history[-1].grid_sha256];target=window.central(config.target_pixels)
    x=source.x[0]+(np.arange(target.width)+target.x0)*np.median(np.diff(source.x))
    y=source.y[0]+(np.arange(target.height)+target.y0)*np.median(np.diff(source.y))
    inside_y=(np.arange(target.height)+target.y0>=0)&(np.arange(target.height)+target.y0<len(source.y))
    inside_x=(np.arange(target.width)+target.x0>=0)&(np.arange(target.width)+target.x0<len(source.x))
    inside=inside_y[:,None]&inside_x[None,:]
    physical=np.isfinite(values)&(values>100)&(values<400)&inside
    rejected=int((~physical).sum());values=np.where(physical,values,np.nan)
    by_id={r.id:r for r in manifest.frames}
    records=[{'id':k,'source':str(by_id[k].source),'sensor':by_id[k].sensor,'nominal_utc':by_id[k].nominal_utc.isoformat(),
              'available_utc':by_id[k].available_utc.isoformat(),'mid_utc':by_id[k].mid_utc.isoformat(),
              'satellite_altitude_m':by_id[k].metadata.get('sat_altitude_m')} for k in inputs.input_frame_ids]
    a=(config.context_pixels-config.target_pixels)//2;n=config.target_pixels
    return ForecastResult(values,case.issue_utc,case.targets,Grid(x,y,source.projection,source.sha256),records,
        [seed+i for i in range(members)],{'checkpoint_sha256':file_hash(checkpoint),'manifest_hash':manifest.sha256,'output_pixels':config.output_pixels,
        'forecast_leads':20,'cadence_minutes':15,'horizon_minutes':300,'nonphysical_or_outside_values':rejected,'case_id':case.id,
        'output_budget':{k:getattr(config,k) for k in ('run_root','output_max_bytes','output_reserve_bytes')},'conditioning':inputs.metadata,'actuals_attached':False,'model_updates':saved['update'],'untrained_pilot':False},
        inputs.background_k[...,a:a+n,a:a+n],inputs.background_confidence[...,a:a+n,a:a+n])