"""Causal time selection; future labels have a separate read path."""
from bisect import bisect_left,bisect_right
from datetime import timedelta
import numpy as np
from .archive import partition_of
from .contracts import Case,TargetSlot,Window,utc,digest


class InsufficientHistoryError(ValueError):pass
class TemporalAccessError(ValueError):pass


def _index(manifest):
    token=(id(manifest.frames),len(manifest.frames))
    old=getattr(manifest,'_sequence_index',None)
    if old is None or old[0]!=token:
        rows=sorted(manifest.frames,key=lambda r:r.available_utc)
        old=(token,rows,[r.available_utc for r in rows],{(r.nominal_utc,r.sensor):r for r in rows})
        manifest._sequence_index=old
    return old[1:]


def issue_clock(t,round_up=True):
    t=utc(t);base=t-timedelta(minutes=13.5)
    seconds=base.timestamp();step=900
    n=np.ceil(seconds/step) if round_up else np.floor(seconds/step)
    return base.fromtimestamp(float(n*step),tz=base.tzinfo)+timedelta(minutes=13.5)


def make_case(manifest,issue_utc,window,partition,config):
    issue=utc(issue_utc)
    if issue_clock(issue)!=issue:raise ValueError('Issue must follow quarter-hour +13m30s clock')
    rows,times,nominals=_index(manifest)
    i=bisect_left(times,issue-timedelta(hours=config.history_hours))
    j=bisect_right(times,issue)
    recent=[r for r in rows[i:j] if r.mid_utc>=issue-timedelta(hours=config.history_hours)]
    if not recent or len(recent)<2:raise InsufficientHistoryError('Fewer than two available history frames')
    history=tuple(sorted(recent,key=lambda r:r.mid_utc)[-config.history_frames:])
    if (issue-history[-1].mid_utc).total_seconds()>config.max_age_minutes*60:raise InsufficientHistoryError('History is stale')
    if partition_of(issue)!=partition or (config.strict_partitions and any(r.partition!=partition for r in history)):
        raise ValueError('History/issue crosses partition')
    grid_hashes={r.grid_sha256 for r in history}
    if len(grid_hashes)!=1:raise ValueError('Incompatible history grids')
    base=issue-timedelta(minutes=config.scan_mid_minutes)
    targets=[]
    for k in range(config.leads):
        nominal=base+timedelta(minutes=config.step_minutes*(k+1))
        mid=nominal+timedelta(minutes=config.scan_mid_minutes)
        if mid<=issue:raise ValueError('Non-positive lead')
        if config.strict_partitions and (partition_of(nominal)!=partition or partition_of(mid)!=partition):raise ValueError('Target crosses partition')
        sensor='3S' if nominal.minute in (0,30) else '3R'
        ref=nominals.get((nominal,sensor))
        if ref is not None:
            if config.strict_partitions and (ref.partition!=partition or partition_of(ref.end_utc)!=partition):raise ValueError('Target scan crosses partition')
            if ref.start_utc<=issue:raise ValueError('Target acquisition has started by issue')
            if abs((ref.mid_utc-mid).total_seconds())>config.target_tolerance_minutes*60 or ref.grid_sha256 not in grid_hashes:ref=None
        targets.append(TargetSlot(nominal,mid,sensor,ref))
    identity=digest({'issue':issue,'window':window,'partition':partition,'manifest':manifest.sha256})[:24]
    return Case(identity,issue,window,history,tuple(targets),partition)


class PastReader:
    def __init__(self,reader,case,strict=True):
        self.reader=reader;self.case=case;self.strict=strict;self.used_ids=[]
        self.manifest=reader.manifest

    def read(self,ref,window):
        if ref.available_utc>self.case.issue_utc or ref.end_utc>self.case.issue_utc:
            raise TemporalAccessError('Unavailable future observation requested')
        if self.strict and ref.partition!=self.case.partition:
            raise TemporalAccessError('Background/context read crosses partition')
        frame=self.reader.read(ref,window)
        if ref.id not in self.used_ids:self.used_ids.append(ref.id)
        return frame


def read_targets(reader,case,target_pixels=128):
    window=case.window.central(target_pixels)
    truth=np.full((len(case.targets),3,target_pixels,target_pixels),np.nan,np.float32)
    valid=np.zeros_like(truth,dtype=bool)
    for i,slot in enumerate(case.targets):
        ref=slot.observed
        if ref is None:continue
        if ref.partition!=case.partition or ref.start_utc<=case.issue_utc:
            raise TemporalAccessError('Invalid target time or partition')
        try:
            frame=reader.read(ref,window)
        except (OSError,ValueError,KeyError) as exc:
            if not hasattr(reader,'rejections'):reader.rejections=[]
            reader.rejections.append({'frame_id':ref.id,'reason':str(exc),'phase':'target'})
            continue
        truth[i]=frame.kelvin;valid[i]=frame.valid
    return truth,valid
