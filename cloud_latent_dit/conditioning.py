from dataclasses import dataclass
import torch
from torch.nn import functional as F


@dataclass
class ConditionBatch:
    local:torch.Tensor
    local_mask:torch.Tensor
    regional:torch.Tensor
    regional_mask:torch.Tensor
    present:torch.Tensor
    ages:torch.Tensor
    history_sensors:torch.Tensor
    advection:torch.Tensor
    advection_mask:torch.Tensor
    motion:torch.Tensor
    geo:torch.Tensor
    leads:torch.Tensor
    target_sensors:torch.Tensor
    target_history:torch.Tensor|None=None
    target_history_mask:torch.Tensor|None=None
    meso:torch.Tensor|None=None
    meso_mask:torch.Tensor|None=None
    advection_confidence:torch.Tensor|None=None

    @classmethod
    def empty(cls,b,config,device):
        h=config.history_frames;t=config.leads;n=config.target_pixels//4
        z=lambda *shape:torch.zeros(shape,device=device)
        return cls(
            z(b,h,8,4,4),z(b,h,1,4,4).bool(),z(b,h,3,4,4),z(b,h,1,4,4).bool(),
            z(b,h).bool(),z(b,h),z(b,h).long(),z(b,t,8,n,n),z(b,t,1,n,n).bool(),
            z(b,t,8,n,n),z(b,16,n,n),torch.arange(1,t+1,device=device)[None].expand(b,-1)*15,z(b,t).long(),
            z(b,h,8,n,n),z(b,h,1,n,n).bool(),z(b,h,8,8,8),z(b,h,1,8,8).bool(),z(b,t,1,n,n)
        )


def masked_pool(values,mask,size=4):
    safe=torch.where(mask,values,torch.zeros_like(values))
    weight=F.adaptive_avg_pool2d(mask.float(),size)
    pooled=F.adaptive_avg_pool2d(safe,size)/weight.clamp_min(1e-6)
    good=weight>.5
    return torch.where(good,pooled,torch.zeros_like(pooled)),good


@torch.no_grad()
def encode_condition(inputs,vae,stats,latent_stats=None):
    if isinstance(inputs,ConditionBatch):return inputs
    device=next(vae.parameters()).device
    tensor=lambda a:torch.as_tensor(a,device=device).unsqueeze(0)
    bg_full=tensor(inputs.background_k);conf_full=tensor(inputs.background_confidence);geo_full=tensor(inputs.geo)
    n=inputs.advection_k.shape[-1];a=(bg_full.shape[-1]-n)//2
    ln=n//4;la=a//4
    local=[];lm=[];meso=[];mm=[];target_hist=[];target_hist_mask=[]
    mean=torch.tensor((latent_stats or {}).get('mean',[0.]*8),device=device).view(1,8,1,1)
    scale=torch.tensor((latent_stats or {}).get('scale',[1.]*8),device=device).view(1,8,1,1)
    for i in range(len(inputs.history_k)):
        p=vae.encode(tensor(inputs.history_k[i]),tensor(inputs.history_valid[i]),bg_full,conf_full,geo_full)
        norm_p=torch.where(p.valid,(p.mean-mean)/scale,torch.zeros_like(p.mean))
        z4,m4=masked_pool(norm_p,p.valid,size=4)
        z8,m8=masked_pool(norm_p,p.valid,size=8)
        local.append(z4);lm.append(m4)
        meso.append(z8);mm.append(m8)
        if a%4==0 and norm_p.shape[-1]>=la+ln:
            zt=norm_p[...,la:la+ln,la:la+ln]
            mt=p.valid[...,la:la+ln,la:la+ln]
        else:
            p_crop=vae.encode(
                tensor(inputs.history_k[i][...,a:a+n,a:a+n]),
                tensor(inputs.history_valid[i][...,a:a+n,a:a+n]),
                bg_full[...,a:a+n,a:a+n],conf_full[...,a:a+n,a:a+n],geo_full[...,a:a+n,a:a+n]
            )
            zt=torch.where(p_crop.valid,(p_crop.mean-mean)/scale,torch.zeros_like(p_crop.mean))
            mt=p_crop.valid
        target_hist.append(zt);target_hist_mask.append(mt)
    local=torch.stack(local,1);lm=torch.stack(lm,1)
    meso=torch.stack(meso,1);mm=torch.stack(mm,1)
    target_hist=torch.stack(target_hist,1);target_hist_mask=torch.stack(target_hist_mask,1)
    coarse=tensor(stats.normalize(inputs.coarse_k));cm=tensor(inputs.coarse_valid).bool()
    h=coarse.shape[1];regional,rm=masked_pool(coarse.flatten(0,1),cm.flatten(0,1),size=4)
    regional=regional.reshape(1,h,3,4,4);rm=rm.all(1,keepdim=True).reshape(1,h,1,4,4)
    bg=bg_full[...,a:a+n,a:a+n];conf=conf_full[...,a:a+n,a:a+n];geo=geo_full[...,a:a+n,a:a+n]
    adv=[];am=[]
    for i in range(len(inputs.lead_minutes)):
        p=vae.encode(tensor(inputs.advection_k[i]),tensor(inputs.advection_valid[i]),bg,conf,geo)
        adv.append(torch.where(p.valid,(p.mean-mean)/scale,torch.zeros_like(p.mean)));am.append(p.valid)
    adv_stack=torch.stack(adv,1);am_stack=torch.stack(am,1)
    latent_size=adv[0].shape[-2:]
    if getattr(inputs,'advection_confidence',None) is not None:
        raw_conf=tensor(inputs.advection_confidence).float().min(dim=2,keepdim=True).values
        adv_conf=F.adaptive_avg_pool2d(raw_conf.flatten(0,1),latent_size).unsqueeze(0)
        adv_conf=torch.where(am_stack,adv_conf.clamp(0.,1.),torch.zeros_like(adv_conf))
    else:
        adv_conf=am_stack.float()
    motion=F.adaptive_avg_pool2d(tensor(inputs.motion_features).flatten(0,1),latent_size).unsqueeze(0)
    return ConditionBatch(
        local,lm,regional,rm,tensor(inputs.frame_present),tensor(inputs.ages_minutes),tensor(inputs.history_sensors),
        adv_stack,am_stack,motion,F.adaptive_avg_pool2d(geo,latent_size),
        tensor(inputs.lead_minutes),tensor(inputs.target_sensors),
        target_hist,target_hist_mask,meso,mm,adv_conf
    )