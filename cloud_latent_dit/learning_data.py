"""Frozen case tables and bounded, reproducible representation examples."""
from pathlib import Path
import json
import numpy as np
import torch
from .contracts import AccessPolicy,Normalization,Window,digest,atomic_json,utc
from .cache import ArtifactCache,CachedReader
from .sampling import RegionalSampler
from .sequences import PastReader,make_case
from .background import BackgroundProvider
from .context import geography
from .motion import motion_pair,advect_to_slots
from .archive import signature
from .checkpoint import source_hash

# Packs written by the first regional run, before refresh was disabled.
LEGACY_REPRESENTATION_HASHES=(
    '12c7f604dfc05a6751ccaa692dc4de894d4c155a5d5c2a1e13c271d9df7a5dec',
)


def cached_representation(cache,key,produce):
    """Reuse an already built example pack when only the implementation hash differs."""
    seen=[]
    for impl in (key['implementation'],*LEGACY_REPRESENTATION_HASHES):
        if impl in seen:continue
        seen.append(impl)
        alt=dict(key);alt['implementation']=impl
        code=digest(alt);dest=cache._path(code+'.bin')
        with cache._locked():
            cache._reload();old=cache.entries.get(code)
            ready=bool(old and dest.is_file() and dest.stat().st_size==old['bytes'])
        if ready:return cache.get_or_create(alt,produce)
    return cache.get_or_create(key,produce)


def make_reader(manifest,config,partitions,receipt=None):
    cache=ArtifactCache(Path(config.cache_root),config.cache_max_bytes,config.cache_reserve_bytes)
    return CachedReader(manifest,AccessPolicy(set(partitions),receipt),cache)


def case_rows(cases):
    return [{'id':c.id,'issue':c.issue_utc.isoformat(),'window':vars(c.window),'partition':c.partition,
             'history':[r.id for r in c.history],'targets':[s.observed.id if s.observed else None for s in c.targets]} for c in cases]


def frozen_cases(manifest,config,run_dir,partition,count,reader,seed=None):
    seed=config.seed if seed is None else seed
    path=Path(run_dir)/('cases_'+partition+'.json')
    if path.exists():
        payload=json.loads(path.read_text())
        if payload['manifest_hash']!=manifest.sha256 or payload['config_hash']!=digest(config.to_dict()):raise ValueError('Case table contract changed; use a new run ID')
        if payload.get('requested_count')!=count or payload.get('requested_seed')!=seed:
            raise ValueError('Requested case count/seed differs from frozen case table')
        cases=[make_case(manifest,utc(r['issue']),Window(**r['window']),partition,config) for r in payload['cases']]
        if digest(case_rows(cases))!=payload['cases_hash']:raise ValueError('Case table reconstruction changed')
        return cases
    sampler=RegionalSampler(manifest,config,config.seed if seed is None else seed,partition,reader)
    cases=[]
    for case in sampler.cases(0,count):
        cases.append(case)
        if len(cases)%32==0:print(json.dumps({'preparing_cases':partition,'completed':len(cases),'total':count}),flush=True)
    rows=case_rows(cases)
    atomic_json(path,{'manifest_hash':manifest.sha256,'config_hash':digest(config.to_dict()),'cases_hash':digest(rows),'requested_count':count,'requested_seed':seed,'cases':rows,'coverage':sampler.coverage_summary()})
    return cases


def fit_normalization(cases,reader,manifest_hash,limit=64):
    if any(c.partition!='train' for c in cases):raise ValueError('Normalization can only fit training observations')
    sums=np.zeros(3);squares=np.zeros(3);counts=np.zeros(3)
    for i in np.linspace(0,len(cases)-1,min(limit,len(cases))).astype(int):
        c=cases[i];p=PastReader(reader,c);f=p.read(c.history[-1],c.window)
        for ch in range(3):
            x=f.kelvin[ch][f.valid[ch]].astype(np.float64)
            sums[ch]+=x.sum();squares[ch]+=(x*x).sum();counts[ch]+=len(x)
    if (counts==0).any():raise ValueError('Cannot fit normalization without observations in each channel')
    mean=sums/counts;scale=np.sqrt(np.maximum(squares/counts-mean*mean,25))
    return Normalization(mean.tolist(),scale.tolist(),'train',manifest_hash)


def tensor_example(arrays,device):
    return {k:torch.as_tensor(v,device=device).unsqueeze(0) for k,v in arrays.items() if isinstance(v,np.ndarray)}



class RefreshedCases:
    """Seeded epoch resampling for training; validation sequences stay fixed."""
    def __init__(self,cases,reader,config):
        self.cases=cases;self.reader=reader;self.config=config;self.epoch=0;self.epoch_cases=cases
        self.refresh=bool(cases) and all(c.partition=='train' for c in cases)
        self.coverage={'epoch':0,'cases':len(cases),'temporal_groups':len({c.issue_utc for c in cases})}
    def __len__(self):return len(self.cases)
    def case_at(self,index):
        if index<0:raise ValueError('Negative training position')
        epoch=index//len(self.cases) if self.refresh else 0
        if epoch!=self.epoch:
            sampler=RegionalSampler(self.reader.manifest,self.config,self.config.seed,'train',self.reader)
            self.epoch_cases=list(sampler.cases(epoch,len(self.cases)));self.epoch=epoch
            self.coverage={**sampler.coverage_summary(),'epoch':epoch,'temporal_groups':len({c.issue_utc for c in self.epoch_cases})}
            print(json.dumps({'training_coverage':self.coverage}),flush=True)
        return self.epoch_cases[index%len(self.cases)]


class RepresentationData(RefreshedCases):
    def __init__(self,cases,reader,config,stats):super().__init__(cases,reader,config);self.stats=stats
    def __len__(self):return len(self.cases)
    def __getitem__(self,index):
        case=self.case_at(index);cfg=self.config
        key={'kind':'representation_v3','implementation':source_hash(),'case':case.id,'manifest':self.reader.manifest.sha256,'stats':vars(self.stats),
             'background':cfg.use_background,'flow':cfg.use_flow,'contrastive':cfg.contrastive_weight,'target':cfg.target_pixels,'encoder':None}
        def produce(path):
            p=PastReader(self.reader,case);latest=case.history[-1];frame=p.read(latest,case.window)
            bg,bgc=BackgroundProvider(cfg,self.stats).estimate(case,p)
            geo=geography(frame.grid,case.issue_utc,frame.metadata)
            n=cfg.target_pixels;a=(cfg.context_pixels-n)//2;crop=(slice(a,a+n),slice(a,a+n))
            fill=np.asarray(self.stats.mean,np.float32)[:,None,None]
            arrays={'kelvin':np.where(frame.valid,frame.kelvin,fill),'valid':frame.valid,'background':bg,'confidence':bgc,'geo':geo,
                    'aligned':np.broadcast_to(fill,frame.kelvin.shape).copy(),'aligned_valid':np.zeros_like(frame.valid),
                    'pair_confidence':np.zeros((1,*frame.valid.shape[-2:]),np.float32)}
            pair=[r for r in case.history[:-1] if r.sensor==latest.sensor]
            if pair and cfg.contrastive_weight>0:
                old=p.read(pair[-1],case.window)
                flow=motion_pair(old,frame,(latest.mid_utc-pair[-1].mid_utc).total_seconds()/60)
                # Flow lives on the latest frame: backward sample old directly.
                from .motion import remap
                yy,xx=np.mgrid[:cfg.context_pixels,:cfg.context_pixels].astype('f4')
                dt=(latest.mid_utc-pair[-1].mid_utc).total_seconds()/60
                for ch in range(3):
                    b=0 if ch<2 else 1;x=xx-flow.rate[b,0]*dt;y=yy-flow.rate[b,1]*dt
                    good=(remap(old.valid[ch].astype('f4'),x,y)>.999)&(flow.confidence[b]>.8)
                    arrays['aligned'][ch]=np.where(good,remap(np.nan_to_num(old.kelvin[ch]),x,y),fill[ch])
                    arrays['aligned_valid'][ch]=good
                arrays['pair_confidence']=flow.confidence.min(0,keepdims=True)
            arrays={k:v[(...,*crop)].astype(bool if v.dtype==bool else np.float16) for k,v in arrays.items()}
            arrays['sensor']=np.array(0 if latest.sensor=='3R' else 1,dtype=np.int64)
            arrays['input_ids']=np.asarray(p.used_ids)
            with path.open('wb') as f:np.savez_compressed(f,**arrays)
        path=cached_representation(self.reader.cache,key,produce)
        with np.load(path,allow_pickle=False) as z:
            verify_dependencies(self.reader,z['input_ids'].tolist())
            return {k:(z[k].astype(np.float32) if z[k].dtype.kind=='f' else z[k].copy()) for k in z.files if k!='input_ids'}


def verify_dependencies(reader,ids):
    for key in ids:
        ref=reader.by_id[key]
        reader.policy.check(ref)
        if signature(ref.source)!=ref.signature:raise ValueError('Source signature changed for cached dependency: '+str(ref.source))
