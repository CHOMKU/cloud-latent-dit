"""Geographic coverage with a bounded past-change emphasis."""
from collections import Counter
from dataclasses import replace
import numpy as np
from pyproj import CRS,Transformer
from .contracts import Window,AccessPolicy
from .archive import RawReader
from .sequences import make_case,issue_clock,PastReader


def projection_crs(p):
    return CRS.from_proj4('+proj=merc +lat_ts={standard_parallel} +lon_0={longitude_of_projection_origin} +a={semi_major_axis} +b={semi_minor_axis} +x_0={false_easting} +y_0={false_northing} +units=m'.format(**p))


def site_window(grid,config):
    x,y=Transformer.from_crs('EPSG:4326',projection_crs(grid.projection),always_xy=True).transform(config.site_lon,config.site_lat)
    row,col=int(np.argmin(abs(grid.y-y))),int(np.argmin(abs(grid.x-x)))
    n=config.context_pixels
    return Window(row-n//2,col-n//2,n,n)


class RegionalSampler:
    def __init__(self,manifest,config,seed,partition='train',reader=None):
        self.manifest=manifest;self.config=config;self.seed=seed;self.partition=partition
        self.reader=reader or RawReader(manifest,AccessPolicy({partition}))
        self.frames=[r for r in manifest.frames if r.partition==partition]
        if not self.frames:raise ValueError('No frames in partition '+partition)
        self.regions=[]
        for key in sorted({r.grid_sha256 for r in self.frames}):
            g=manifest.grids[key]
            if config.sampling=='site':
                self.regions.append((key,site_window(g,config)))
            else:
                n=config.target_pixels;c=config.context_pixels
                for row in range(n//2,len(g.y),n):
                    for col in range(n//2,len(g.x),n):self.regions.append((key,Window(row-c//2,col-c//2,c,c)))
        self.issues=sorted({issue_clock(r.available_utc) for r in self.frames})
        self.counts=Counter();self.selected=[]

    def _candidate(self,rng,region_index):
        key,w=self.regions[region_index]
        for _ in range(200):
            issue=self.issues[int(rng.integers(len(self.issues)))]
            try:case=make_case(self.manifest,issue,w,self.partition,self.config)
            except ValueError:continue
            if case.history[-1].grid_sha256!=key:continue
            if sum(s.observed is not None for s in case.targets)<4:continue
            return case
        raise ValueError('No complete causal sequence for region/partition')

    def _change(self,case):
        rows=[r for r in case.history if r.sensor==case.history[-1].sensor]
        if len(rows)<2:return 0.
        past=PastReader(self.reader,case,self.config.strict_partitions)
        try:
            a=past.read(rows[-2],case.window.central(self.config.target_pixels))
            b=past.read(rows[-1],case.window.central(self.config.target_pixels))
        except (OSError,ValueError):return 0.
        good=a.valid[0]&b.valid[0]
        return float(np.mean(abs(b.kelvin[0][good]-a.kelvin[0][good]))) if good.any() else 0.

    def cases(self,epoch=0,count=None):
        rng=np.random.default_rng(np.random.SeedSequence([self.seed,epoch]))
        order=rng.permutation(len(self.regions));count=count or len(self.regions)*4
        group_issue=None
        for i in range(count):
            region=int(order[i%len(order)])
            if self.partition!='train' or self.config.sampling=='site' or i%32==0:
                case=self._candidate(rng,region);group_issue=case.issue_utc
            else:
                key,window=self.regions[region]
                case=make_case(self.manifest,group_issue,window,self.partition,self.config)
                if case.history[-1].grid_sha256!=key:case=self._candidate(rng,region)
            score=0.;component='coverage'
            if i%5==4 and self.partition=='train':
                candidates=[case]
                for _ in range(3):
                    region_key,window=self.regions[int(rng.integers(len(self.regions)))]
                    alternate=self._candidate(rng,0) if self.config.sampling=='site' else make_case(self.manifest,group_issue,window,self.partition,self.config)
                    if alternate.history[-1].grid_sha256==region_key:candidates.append(alternate)
                scores=[self._change(c) for c in candidates]
                selected=int(np.argmax(scores));case=candidates[selected];score=scores[selected];component='history_change'
            self.counts[component+'_cases']+=1
            self.counts['year_'+str(case.issue_utc.year)]+=1
            self.counts['sensor_'+case.history[-1].sensor]+=1
            self.selected.append({'case_id':case.id,'origin':[case.window.y0,case.window.x0],'component':component,'past_change_k':score})
            yield case

    def coverage_summary(self):
        return {**dict(self.counts),'eligible_regions':len(self.regions),'visited_regions':len({tuple(r['origin']) for r in self.selected}),
                'component_weights':{'coverage':.8,'history_change':.2},'history_selection':'maximum of four past-only candidates; no inverse-probability claim',
                'selection_count':len(self.selected),'sampling':self.config.sampling,'partition':self.partition}
