from __future__ import annotations
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import os
import time  
import uuid
import numpy as np

UTC = timezone.utc
CHANNELS = ('TIR1','TIR2','WV')


def utc(value):
    t=value if isinstance(value,datetime) else datetime.fromisoformat(str(value).replace('Z','+00:00'))
    if t.tzinfo is None or t.utcoffset() is None: raise ValueError('Explicit timezone required')
    return t.astimezone(UTC)


def jsonable(value):
    if isinstance(value,datetime): return value.isoformat()
    if isinstance(value,Path): return str(value)
    if isinstance(value,np.ndarray): return value.tolist()
    if isinstance(value,np.generic): return value.item()
    if hasattr(value,'__dataclass_fields__'): return jsonable(asdict(value))
    if isinstance(value,dict): return {str(k):jsonable(v) for k,v in value.items()}
    if isinstance(value,(list,tuple,set)): return [jsonable(v) for v in value]
    return value


def digest(value):
    return hashlib.sha256(json.dumps(jsonable(value),sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def atomic_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    try:
        temp.write_text(json.dumps(jsonable(value),indent=2,allow_nan=False),encoding='utf-8')
        for attempt in range(7):
            try:
                os.replace(temp,path)
                break
            except PermissionError:
                if attempt==6:raise
                time.sleep(.05*2**attempt)
    finally:
        if temp.exists():temp.unlink()


@dataclass(frozen=True)
class Window:
    y0:int
    x0:int
    height:int
    width:int
    def __post_init__(self):
        if self.height<1 or self.width<1: raise ValueError('Empty window')
    def central(self,n):
        if n>min(self.height,self.width): raise ValueError('Central crop exceeds window')
        return Window(self.y0+(self.height-n)//2,self.x0+(self.width-n)//2,n,n)


@dataclass
class Grid:
    x:np.ndarray
    y:np.ndarray
    projection:dict
    sha256:str


@dataclass(frozen=True)
class FrameRef:
    id:str
    source:Path
    signature:str
    sensor:str
    nominal_utc:datetime
    start_utc:datetime
    end_utc:datetime
    mid_utc:datetime
    available_utc:datetime
    grid_sha256:str
    partition:str
    metadata:dict=field(default_factory=dict,compare=False,hash=False)


@dataclass
class Manifest:
    frames:list[FrameRef]
    grids:dict[str,Grid]
    rejected:list[dict]
    sha256:str=''
    raw_root:str=''


@dataclass(frozen=True)
class AccessPolicy:
    allowed_partitions:set[str]
    frozen_evaluation_hash:str|None=None
    def check(self,ref):
        if ref.partition not in self.allowed_partitions:
            raise PermissionError('Payload partition not allowed: '+ref.partition)
        if ref.partition=='later' and not self.frozen_evaluation_hash:
            raise PermissionError('October payload locked until evaluation is frozen')


@dataclass
class CalibratedFrame:
    kelvin:np.ndarray
    valid:np.ndarray
    grid:Grid
    metadata:dict


@dataclass(frozen=True)
class TargetSlot:
    nominal_utc:datetime
    estimated_mid_utc:datetime
    sensor:str
    observed:FrameRef|None


@dataclass(frozen=True)
class Case:
    id:str
    issue_utc:datetime
    window:Window
    history:tuple[FrameRef,...]
    targets:tuple[TargetSlot,...]
    partition:str


@dataclass
class Normalization:
    mean:list[float]=field(default_factory=lambda:[270.,270.,240.])
    scale:list[float]=field(default_factory=lambda:[35.,35.,25.])
    fit_partition:str='unfitted'
    manifest_hash:str=''
    def normalize(self,x):
        shape=(1,)*(x.ndim-3)+(3,1,1)
        return (x-np.asarray(self.mean,np.float32).reshape(shape))/np.asarray(self.scale,np.float32).reshape(shape)


@dataclass
class ForecastInputs:
    history_k:np.ndarray
    history_valid:np.ndarray
    frame_present:np.ndarray
    ages_minutes:np.ndarray
    history_sensors:np.ndarray
    coarse_k:np.ndarray
    coarse_valid:np.ndarray
    geo:np.ndarray
    background_k:np.ndarray
    background_confidence:np.ndarray
    advection_k:np.ndarray
    advection_valid:np.ndarray
    motion_features:np.ndarray
    lead_minutes:np.ndarray
    target_sensors:np.ndarray
    input_frame_ids:tuple[str,...]
    metadata:dict=field(default_factory=dict)
    advection_confidence:np.ndarray|None=None


@dataclass
class TrainingExample:
    inputs:ForecastInputs
    target_k:np.ndarray
    target_valid:np.ndarray
    case_id:str


@dataclass
class ForecastResult:
    members_k:np.ndarray
    issue_utc:datetime
    targets:tuple[TargetSlot,...]
    grid:Grid
    input_records:list[dict]
    seeds:list[int]
    provenance:dict
    background_k:np.ndarray|None=None
    background_confidence:np.ndarray|None=None
