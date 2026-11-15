"""All conditioning is obtained through PastReader; targets are never read here."""
import numpy as np
from pyproj import Transformer
from .contracts import ForecastInputs, Window
from .cache import masked_resize
from .sampling import projection_crs
from .motion import motion_pair,advect_to_slots

GEO_CHANNELS=('sin_lat','cos_lat','sin_lon','cos_lon','x_scaled','y_scaled',
              'mercator_scale','solar_sin','solar_cos','season_sin','season_cos',
              'azimuth_sin','azimuth_cos','elevation_sin','elevation_cos','view_available')


def geography(grid,time,metadata):
    xx,yy=np.meshgrid(grid.x,grid.y)
    lon,lat=Transformer.from_crs(projection_crs(grid.projection),'EPSG:4326',always_xy=True).transform(xx,yy)
    lat=np.deg2rad(lat);lonr=np.deg2rad(lon)
    solar=(time.hour+time.minute/60+time.second/3600+lon/15)*2*np.pi/24
    season=2*np.pi*(time.timetuple().tm_yday-1)/365.25
    full=lambda a:np.full_like(xx,a)
    have='sat_azimuth_deg' in metadata and 'sat_elevation_deg' in metadata
    az,el=np.deg2rad(metadata.get('sat_azimuth_deg',0)),np.deg2rad(metadata.get('sat_elevation_deg',0))
    return np.nan_to_num(np.stack([np.sin(lat),np.cos(lat),np.sin(lonr),np.cos(lonr),
        xx/6e6,yy/6e6,1/np.maximum(np.cos(lat),.1),np.sin(solar),np.cos(solar),
        full(np.sin(season)),full(np.cos(season)),full(np.sin(az) if have else 0),
        full(np.cos(az) if have else 0),full(np.sin(el) if have else 0),
        full(np.cos(el) if have else 0),full(float(have))]),nan=0).astype(np.float32)


def build_inputs(case,past,background,stats,config):
    n=config.context_pixels;t=config.history_frames;q=config.target_pixels
    fill=np.asarray(stats.mean,np.float32)[:,None,None]
    hk=np.broadcast_to(fill,(t,3,n,n)).copy();hv=np.zeros_like(hk,bool)
    present=np.zeros(t,bool);ages=np.zeros(t,np.float32);sensors=np.zeros(t,np.int64)
    frames=[];coarse=[];cm=[];offset=t-len(case.history)
    for i,ref in enumerate(case.history,offset):
        frame=past.read(ref,case.window);frames.append(frame)
        hk[i]=np.where(frame.valid,frame.kelvin,fill);hv[i]=frame.valid
        present[i]=True;ages[i]=(case.issue_utc-ref.mid_utc).total_seconds()/60;sensors[i]=0 if ref.sensor=='3R' else 1
        g=past.manifest.grids[ref.grid_sha256]
        full=past.read(ref,Window(0,0,len(g.y),len(g.x)))
        z,m=masked_resize(full.kelvin,full.valid,config.coarse_pixels)
        coarse.append(np.where(m,z,fill));cm.append(m)
    ck=np.broadcast_to(fill,(t,*coarse[0].shape)).copy();cv=np.zeros_like(ck,bool)
    ck[offset:]=coarse;cv[offset:]=cm
    bg,bgc=background.estimate(case,past)
    geo=geography(frames[-1].grid,case.issue_utc,frames[-1].metadata)
    adv=np.broadcast_to(fill,(len(case.targets),3,n,n)).copy();av=np.zeros_like(adv,bool)
    mf=np.zeros((len(case.targets),8,n,n),np.float32);ac=np.zeros_like(adv,np.float32)
    if config.use_flow:
        for sensor in ('3R','3S'):
            paired=[(r,f) for r,f in zip(case.history,frames) if r.sensor==sensor]
            if len(paired)<2:continue
            (a,old),(b,new)=paired[-2:]
            motion=motion_pair(old,new,(b.mid_utc-a.mid_utc).total_seconds()/60)
            ids=[i for i,s in enumerate(case.targets) if s.sensor==sensor]
            z,m,confidence=advect_to_slots(new,motion,[case.targets[i] for i in ids],return_confidence=True)
            adv[ids]=np.where(m,z,fill);av[ids]=m;ac[ids]=confidence
            features=np.concatenate([motion.rate.reshape(4,n,n),motion.confidence,
                                     motion.divergence.mean(0,keepdims=True),motion.shear.mean(0,keepdims=True)])
            mf[ids]=features
    a=(n-q)//2;crop=(slice(a,a+q),slice(a,a+q))
    return ForecastInputs(hk,hv,present,ages,sensors,ck,cv,geo,bg,bgc,
        adv[(...,*crop)],av[(...,*crop)],mf[(...,*crop)],
        np.array([(s.estimated_mid_utc-case.issue_utc).total_seconds()/60 for s in case.targets],np.float32),
        np.array([0 if s.sensor=='3R' else 1 for s in case.targets],np.int64),tuple(past.used_ids),
        {'geo_channels':GEO_CHANNELS,'background':'past-only-q90-TIR; WV dynamic',
         'flow_units':'pixels/minute','flags':frames[-1].metadata.get('flags',[])},advection_confidence=ac[(...,*crop)])
