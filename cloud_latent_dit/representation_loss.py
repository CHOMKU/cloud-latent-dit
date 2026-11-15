"""Observation masks, never predicted cloud masks, control reconstruction loss."""
import torch
from torch.nn import functional as F


class EmptyObservationError(ValueError):pass


def representation_loss(reconstruction,target,valid,posterior,contrastive_pairs=None,weights=None):
    weights=weights or {};valid=valid.bool()&torch.isfinite(target)
    if not valid.any():raise EmptyObservationError('No observed target pixels; skip and count this batch')
    scale=torch.as_tensor(weights.get('scale',[35.,35.,25.]),device=target.device).view(1,3,1,1)
    rec=torch.where(valid,reconstruction.float(),torch.zeros_like(target).float())/scale
    truth=torch.where(valid,target.float(),torch.zeros_like(target).float())/scale
    l1=(rec-truth).abs()[valid].mean()
    edges=[]
    for dim in (-1,-2):
        mask=valid.narrow(dim,1,valid.shape[dim]-1)&valid.narrow(dim,0,valid.shape[dim]-1)
        if mask.any():edges.append((rec.diff(dim=dim)-truth.diff(dim=dim)).abs()[mask].mean())
    edge=torch.stack(edges).mean() if edges else l1*0
    pm=posterior.valid.expand_as(posterior.mean)
    kl_values=.5*(posterior.mean.float().square()+posterior.logvar.float().exp()-1-posterior.logvar.float())
    kl=kl_values[pm].mean() if pm.any() else l1*0
    contrastive=l1*0;pair_count=0
    if contrastive_pairs is not None:
        a,b,confidence=contrastive_pairs;keep=confidence>.8;a=a[keep];b=b[keep];pair_count=len(a)
        if pair_count>=2:
            logits=F.normalize(a.float(),dim=-1)@F.normalize(b.float(),dim=-1).T/.1
            labels=torch.arange(pair_count,device=a.device)
            contrastive=(F.cross_entropy(logits,labels)+F.cross_entropy(logits.T,labels))/2
    loss=l1+.1*edge+float(weights.get('kl',0))*kl+float(weights.get('contrastive',.01))*contrastive
    if not torch.isfinite(loss):raise FloatingPointError('Non-finite representation loss')
    return {'loss':loss,'reconstruction':l1,'edge':edge,'kl':kl,'contrastive':contrastive,
            'observed_pixels':int(valid.sum()),'contrastive_pairs':pair_count}
