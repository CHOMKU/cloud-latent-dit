"""Quota-limited owned artifacts and calibrated field reuse."""
from collections import OrderedDict
from pathlib import Path
import json
import os
import shutil
import time
import uuid
import cv2
import numpy as np
from .archive import RawReader,signature
from .contracts import digest,atomic_json,Window,Grid,CalibratedFrame


from .artifact_cache import ArtifactCache


def masked_resize(values,valid,longest=128):
    h,w=values.shape[-2:];scale=min(1.,longest/max(h,w))
    size=(max(1,int(round(w*scale))),max(1,int(round(h*scale))))
    numerator=np.stack([cv2.resize(np.where(m,z,0).astype(np.float32),size,interpolation=cv2.INTER_AREA) for z,m in zip(values,valid)])
    weight=np.stack([cv2.resize(m.astype(np.float32),size,interpolation=cv2.INTER_AREA) for m in valid])
    good=weight>.5
    out=np.divide(numerator,weight,out=np.zeros_like(numerator),where=weight>0)
    out[~good]=np.nan
    return out,good


class CachedReader(RawReader):
    def __init__(self,manifest,policy,cache):
        super().__init__(manifest,policy);self.cache=cache;self.memory=OrderedDict()

    def read(self,ref,window):
        self.policy.check(ref)
        if self.by_id.get(ref.id)!=ref or signature(ref.source)!=ref.signature:raise ValueError('Source/manifest signature changed')
        grid=self.manifest.grids[ref.grid_sha256]
        if ref.id in self.memory:
            data=self.memory.pop(ref.id);self.memory[ref.id]=data
        else:
            key={'source':str(ref.source),'signature':ref.signature,'grid':ref.grid_sha256,'calibration':'file_specific_lut_v1','window':'full','preprocessing':'Kelvin-float16-NaN','partition':ref.partition,'encoder':None}
            def write(path):
                frame=super(CachedReader,self).read(ref,Window(0,0,len(grid.y),len(grid.x)))
                with path.open('wb') as f:np.save(f,frame.kelvin.astype(np.float16),allow_pickle=False)
            path=self.cache.get_or_create(key,write)
            data=np.load(path,allow_pickle=False)
            if data.shape!=(3,len(grid.y),len(grid.x)):raise ValueError('Invalid cached field shape')
            self.memory[ref.id]=data
            while len(self.memory)>64:self.memory.popitem(last=False)
        h,w=window.height,window.width
        out=np.full((3,h,w),np.nan,np.float32)
        ya,xa=max(0,window.y0),max(0,window.x0)
        yb,xb=min(len(grid.y),window.y0+h),min(len(grid.x),window.x0+w)
        if yb>ya and xb>xa:out[:,ya-window.y0:yb-window.y0,xa-window.x0:xb-window.x0]=data[:,ya:yb,xa:xb]
        x=grid.x[0]+(np.arange(w)+window.x0)*np.median(np.diff(grid.x))
        y=grid.y[0]+(np.arange(h)+window.y0)*np.median(np.diff(grid.y))
        meta={**ref.metadata,'id':ref.id,'sensor':ref.sensor,'source':str(ref.source),'nominal_utc':ref.nominal_utc.isoformat(),'mid_utc':ref.mid_utc.isoformat(),'available_utc':ref.available_utc.isoformat()}
        meta['flags']=list(meta.get('flags',[]))+['cached_pixel_view_angles_unavailable','float16_kelvin_cache']
        self.used_ids.append(ref.id)
        return CalibratedFrame(out,np.isfinite(out),Grid(x,y,grid.projection,grid.sha256),meta)
