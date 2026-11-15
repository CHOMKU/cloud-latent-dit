"""Issue-available warm reference, with explicit uncertainty under cold cover."""
from datetime import timedelta
import warnings
import numpy as np


def cloud_proxy(tir1,reference):
    return 1/(1+np.exp(-np.clip((reference-tir1-6.)/3.,-40,40)))


class BackgroundProvider:
    def __init__(self,config,stats=None):self.config=config;self.stats=stats

    def estimate(self,case,past):
        shape=(3,case.window.height,case.window.width)
        means=np.array(self.stats.mean if self.stats else [285.,283.,240.],np.float32)
        fallback=np.broadcast_to(means[:,None,None],shape).copy()
        zero=np.zeros((1,*shape[-2:]),np.float32)
        if not self.config.use_background:return fallback,zero
        latest=case.history[-1]
        candidates=[]
        for r in past.manifest.frames:
            if r.id==latest.id or r.sensor!=latest.sensor or r.grid_sha256!=latest.grid_sha256:continue
            if r.partition!=case.partition or r.available_utc>case.issue_utc or r.mid_utc>=latest.mid_utc:continue
            if r.mid_utc<case.issue_utc-timedelta(days=30):continue
            phase=abs(((r.mid_utc-case.issue_utc).total_seconds()/3600+12)%24-12)
            if phase<=2:candidates.append(r)
        candidates.sort(key=lambda r:r.mid_utc)
        if len(candidates)>16:
            candidates=[candidates[i] for i in np.linspace(0,len(candidates)-1,16).astype(int)]
        values=[]
        for r in candidates:
            try:values.append(past.read(r,case.window).kelvin[:2])
            except (OSError,ValueError,KeyError):continue
        if not values:return fallback,zero
        stack=np.stack(values)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning)
            reference=np.nanpercentile(stack,90,axis=0)
            low=np.nanpercentile(stack,10,axis=0)
        support=np.isfinite(stack).sum(axis=0).min(axis=0)/8.
        # Persistent cold cover is NOT evidence for a clear-surface temperature.
        warmth=1/(1+np.exp(-np.clip((reference[0]-270)/5,-30,30)))
        stability=np.exp(-np.nan_to_num(reference[0]-low[0],nan=100)/25)
        confidence=np.clip(support,0,1)*warmth*stability
        confidence=np.nan_to_num(confidence,nan=0).astype(np.float32)[None]
        fallback[:2]=np.where(np.isfinite(reference),reference,fallback[:2])
        return fallback,confidence
