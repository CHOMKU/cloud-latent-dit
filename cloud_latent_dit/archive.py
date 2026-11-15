"""File-specific calibrated windows and immutable archive indexing."""
from __future__ import annotations
from collections import Counter
from datetime import datetime,timedelta,timezone
from pathlib import Path
import hashlib
import json
import re
import h5py
import numpy as np
from .contracts import (FrameRef,Grid,Manifest,Window,CalibratedFrame,AccessPolicy,
                        CHANNELS,UTC,digest,jsonable,atomic_json,utc)

PROJECTION_KEYS=('grid_mapping_name','standard_parallel','longitude_of_projection_origin',
                 'semi_major_axis','semi_minor_axis','false_easting','false_northing')
MONTHS={s:i+1 for i,s in enumerate('JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC'.split())}


def scalar(x):
    v=np.asarray(x).squeeze().item()
    return v.decode().strip() if isinstance(v,bytes) else v


def nominal_timestamp(path):
    m=re.search(r'_(\d{2})([A-Z]{3})(\d{4})_(\d{2})(\d{2})_',Path(path).name)
    if not m: raise ValueError('Invalid nominal filename')
    d,mon,y,h,mi=m.groups()
    return datetime(int(y),MONTHS[mon],int(d),int(h),int(mi),tzinfo=UTC)


def acquisition_timestamp(value):
    value=str(scalar(value))
    for fmt in ('%d-%b-%YT%H:%M:%S.%f','%d-%b-%YT%H:%M:%S'):
        try:return datetime.strptime(value,fmt).replace(tzinfo=UTC)
        except ValueError:pass
    raise ValueError('Invalid acquisition timestamp: '+value)


def partition_of(t):
    t=utc(t)
    if t.year in (2024,2025):return 'train'
    if datetime(2026,6,1,tzinfo=UTC)<=t<datetime(2026,9,1,tzinfo=UTC):return 'train'
    if datetime(2026,9,1,tzinfo=UTC)<=t<datetime(2026,9,8,tzinfo=UTC):return 'validation'
    if datetime(2026,9,8,tzinfo=UTC)<=t<datetime(2026,9,21,tzinfo=UTC):return 'historical'
    if t.date()==datetime(2026,10,5).date():return 'later'
    return 'excluded'


def signature(path):
    s=Path(path).stat()
    return f'{s.st_size}:{s.st_mtime_ns}'


def read_grid(f):
    p={k:scalar(f['Projection_Information'].attrs[k]) for k in PROJECTION_KEYS}
    x,y=np.asarray(f['X'][:],np.float64),np.asarray(f['Y'][:],np.float64)
    if p['grid_mapping_name'].lower()!='mercator':raise ValueError('Unsupported projection')
    if x.ndim!=1 or y.ndim!=1 or min(len(x),len(y))<2 or not np.isfinite(x).all() or not np.isfinite(y).all():raise ValueError('Invalid grid')
    if not (np.all(np.diff(x)>0) and np.all(np.diff(y)<0)) or not (np.allclose(np.diff(x),np.median(np.diff(x))) and np.allclose(np.diff(y),np.median(np.diff(y)))):raise ValueError('Nonuniform grid')
    return Grid(x,y,p,digest({'x':x,'y':y,'projection':p}))


def _manifest_payload(m):
    return {'version':1,'raw_root':m.raw_root,'frames':jsonable(m.frames),'grids':jsonable(m.grids),'rejected':m.rejected}


def scan_archive(raw_root,config,progress=None):
    root=Path(raw_root).resolve()
    if not root.is_dir():raise ValueError('Raw root does not exist')
    frames=[];grids={};rejected=[]
    paths=sorted(root.rglob('*.h5'))
    for i,path in enumerate(paths):
        try:
            nominal=nominal_timestamp(path); partition=partition_of(nominal)
            if partition=='excluded':raise ValueError('outside_declared_partitions')
            with h5py.File(path,'r') as f:
                sensor={'INSAT-3DR':'3R','INSAT-3DS':'3S'}.get(str(scalar(f.attrs['Satellite_Name'])))
                if sensor is None or not path.name.startswith(sensor+'IMG_'):raise ValueError('Sensor metadata mismatch')
                start=acquisition_timestamp(f.attrs['Acquisition_Start_Time']);end=acquisition_timestamp(f.attrs['Acquisition_End_Time'])
                if not 0<(end-start).total_seconds()<=3600:raise ValueError('Invalid scan interval')
                if abs((start-nominal).total_seconds())>600:raise ValueError('Nominal/acquisition mismatch')
                grid=read_grid(f)
                for c in CHANNELS:
                    for k in ('IMG_'+c,'IMG_'+c+'_TEMP'):
                        if k not in f:raise ValueError('Missing channel or LUT: '+k)
                    if f['IMG_'+c].shape!=(1,len(grid.y),len(grid.x)):raise ValueError('Channel grid shape mismatch')
                    if f['IMG_'+c].dtype.kind not in 'iu':raise ValueError('Non-integer counts')
                    if f['IMG_'+c+'_TEMP'].size<2:raise ValueError('Empty LUT')
                meta={'satellite_name':str(scalar(f.attrs['Satellite_Name'])),
                      'flags':['pixel_acquisition_time_unknown','midpoint_is_scan_estimate','availability_uses_configured_latency']}
                for k in ('Observed_Altitude(km)','Nominal_Altitude(km)'):
                    if k in f.attrs:
                        v=float(scalar(f.attrs[k]))
                        if 30000<=v<=45000:
                            meta['sat_altitude_m']=v*1000;meta['sat_altitude_source']=k;break
            grids[grid.sha256]=grid
            frames.append(FrameRef(digest(str(path))[:24],path,signature(path),sensor,nominal,start,end,start+(end-start)/2,end+timedelta(minutes=config.latency_minutes),grid.sha256,partition,meta))
        except (OSError,ValueError,KeyError,TypeError,IndexError) as exc:
            rejected.append({'source':str(path),'reason':str(exc),'type':type(exc).__name__})
        if progress and (i+1)%250==0:progress({'processed':i+1,'total':len(paths),'accepted_headers':len(frames),'rejected':len(rejected)})
    counts=Counter((r.sensor,r.nominal_utc) for r in frames)
    keep=[]
    for r in frames:
        if counts[(r.sensor,r.nominal_utc)]>1:rejected.append({'source':str(r.source),'reason':'duplicate_sensor_nominal_timestamp','type':'ValueError'})
        else:keep.append(r)
    m=Manifest(sorted(keep,key=lambda r:(r.nominal_utc,r.sensor)),grids,rejected,raw_root=str(root))
    m.sha256=digest(_manifest_payload(m))
    return m


def save_manifest(manifest,out):
    payload=_manifest_payload(manifest)
    manifest.sha256=digest(payload)
    atomic_json(out,{**payload,'sha256':manifest.sha256})
    return manifest.sha256


def load_manifest(path):
    d=json.loads(Path(path).read_text(encoding='utf-8'));stored=d.pop('sha256')
    if digest(d)!=stored:raise ValueError('Manifest hash mismatch')
    frames=[]
    for row in d['frames']:
        row['source']=Path(row['source'])
        for k in ('nominal_utc','start_utc','end_utc','mid_utc','available_utc'):row[k]=utc(row[k])
        frames.append(FrameRef(**row))
    grids={k:Grid(np.asarray(v['x']),np.asarray(v['y']),v['projection'],v['sha256']) for k,v in d['grids'].items()}
    return Manifest(frames,grids,d['rejected'],stored,d['raw_root'])


class RawReader:
    def __init__(self,manifest,policy):
        self.manifest=manifest;self.policy=policy;self.payload_reads=0;self.used_ids=[]
        self.by_id={r.id:r for r in manifest.frames}

    def read(self,ref,window):
        self.policy.check(ref)
        if self.by_id.get(ref.id)!=ref:raise ValueError('Frame not in frozen manifest')
        if signature(ref.source)!=ref.signature:raise ValueError('Source signature changed since manifest')
        g=self.manifest.grids[ref.grid_sha256]
        y0,x0=max(0,window.y0),max(0,window.x0)
        y1,x1=min(len(g.y),window.y0+window.height),min(len(g.x),window.x0+window.width)
        out=np.full((3,window.height,window.width),np.nan,np.float32)
        meta={**ref.metadata,'id':ref.id,'source':str(ref.source),'sensor':ref.sensor,'nominal_utc':ref.nominal_utc.isoformat(),'mid_utc':ref.mid_utc.isoformat(),'available_utc':ref.available_utc.isoformat()}
        with h5py.File(ref.source,'r') as f:
            actual=read_grid(f)
            if actual.sha256!=ref.grid_sha256:raise ValueError('Source grid changed')
            if y1>y0 and x1>x0:
                dy,dx=slice(y0-window.y0,y1-window.y0),slice(x0-window.x0,x1-window.x0)
                for i,c in enumerate(CHANNELS):
                    ds=f['IMG_'+c];lut_ds=f['IMG_'+c+'_TEMP']
                    counts=ds[0,y0:y1,x0:x1]
                    lut=np.asarray(lut_ds[:],np.float32).squeeze()
                    if lut.ndim!=1:raise ValueError('Invalid LUT dimensionality')
                    valid=(counts>=0)&(counts<len(lut))&(counts!=scalar(ds.attrs['_FillValue']))
                    values=lut[np.clip(counts,0,len(lut)-1)]
                    valid &= np.isfinite(values)&(values>100)&(values<400)
                    if '_FillValue' in lut_ds.attrs:valid &= values!=scalar(lut_ds.attrs['_FillValue'])
                    out[i,dy,dx]=np.where(valid,values,np.nan)
                cy,cx=(y0+y1-1)//2,(x0+x1-1)//2
                for key,name in [('Sat_Azimuth','sat_azimuth_deg'),('Sat_Elevation','sat_elevation_deg')]:
                    if key in f:
                        ds=f[key];v=scalar(ds[0,cy,cx])
                        if v!=scalar(ds.attrs.get('_FillValue',65535)):
                            meta[name]=v*float(scalar(ds.attrs.get('scale_factor',1)))+float(scalar(ds.attrs.get('add_offset',0)))
        self.payload_reads+=1;self.used_ids.append(ref.id)
        x=g.x[0]+(np.arange(window.width)+window.x0)*np.median(np.diff(g.x))
        y=g.y[0]+(np.arange(window.height)+window.y0)*np.median(np.diff(g.y))
        return CalibratedFrame(out,np.isfinite(out),Grid(x,y,g.projection,g.sha256),meta)
