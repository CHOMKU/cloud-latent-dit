"""Scores use observed truth independently of optical-flow confidence."""
import numpy as np
from scipy import ndimage,optimize,special

FSS_WINDOWS=(1,3,5,9)


def mean_or_none(values):return float(np.mean(values)) if np.size(values) else None


def reliability(probability,event,valid,bins=10):
    result=[]
    for i in range(bins):
        mask=valid&(probability>=i/bins)&((probability<(i+1)/bins) if i<bins-1 else (probability<=1))
        result.append({'low':i/bins,'high':(i+1)/bins,'count':int(mask.sum()),
            'mean_probability':mean_or_none(probability[mask]),'observed_frequency':mean_or_none(event[mask])})
    return result


def minimum_area(mask,minimum=4):
    labels,n=ndimage.label(mask)
    sizes=np.bincount(labels.ravel());keep=sizes>=minimum;keep[0]=False
    return keep[labels] if n else np.zeros_like(mask)


def fss(predicted,event,valid,window):
    support=ndimage.uniform_filter(valid.astype(float),window,mode='constant')
    a=ndimage.uniform_filter((predicted&valid).astype(float),window,mode='constant')/np.maximum(support,1e-12)
    b=ndimage.uniform_filter((event&valid).astype(float),window,mode='constant')/np.maximum(support,1e-12)
    use=valid&(support>.5);den=(a[use]**2+b[use]**2).sum()
    return float(1-((a[use]-b[use])**2).sum()/den) if den>0 else None


def objects(field,valid):
    labels,n=ndimage.label((field<245)&valid);result=[]
    for i in range(1,n+1):
        mask=labels==i;y,x=np.where(mask)
        if len(x)>=4:result.append({'area':int(len(x)),'y':float(y.mean()),'x':float(x.mean()),'mean_k':float(field[mask].mean())})
    return result


def object_scores(predicted,truth,valid):
    p=objects(predicted,valid);t=objects(truth,valid);matches=[]
    if p and t:
        distances=np.array([[np.hypot(a['y']-b['y'],a['x']-b['x']) for b in t] for a in p])
        rows,cols=optimize.linear_sum_assignment(distances)
        for i,j in zip(rows,cols):
            if distances[i,j]<=32:matches.append({'centroid_error_pixels':float(distances[i,j]),'area_error_pixels':p[i]['area']-t[j]['area'],'mean_temperature_error_k':p[i]['mean_k']-t[j]['mean_k']})
    return {'predicted_objects':len(p),'observed_objects':len(t),'matched_objects':len(matches),'matches':matches}


def score_fields(members,truth,truth_valid,advection,advection_confidence,case_metadata):
    members=np.asarray(members,float);truth=np.asarray(truth,float)
    if members.ndim!=5 or members.shape[1:]!=truth.shape:raise ValueError('Expected members [M,T,3,H,W] and truth [T,3,H,W]')
    observed=np.asarray(truth_valid,bool)&np.isfinite(truth)
    forecast_valid=np.isfinite(members).all(0);score_valid=observed&forecast_valid
    safe=np.where(np.isfinite(members),members,0);average=safe.mean(0);spread=safe.std(0)
    sorted_members=np.sort(safe,axis=0);m=len(members)
    coefficients=(2*np.arange(1,m+1)-m-1).reshape(m,1,1,1,1)
    crps=np.abs(safe-truth).mean(0)-(coefficients*sorted_members).sum(0)/(m*m)
    probability=(safe[:,:,0]<245).mean(0);event=truth[:,0]<245
    confidence=np.asarray(advection_confidence)
    if confidence.ndim==4:confidence=confidence[:,0]
    records=[];events=[];initiation=[];obj=[]
    for lead in range(truth.shape[0]):
        for ch in range(3):
            use=score_valid[lead,ch];err=average[lead,ch][use]-truth[lead,ch][use]
            records.append({'lead_minutes':15*(lead+1),'channel':('TIR1','TIR2','WV')[ch],
                'observed_count':int(observed[lead,ch].sum()),'scored_count':int(use.sum()),
                'missing_forecast_count':int((observed[lead,ch]&~forecast_valid[lead,ch]).sum()),
                'mae_k':mean_or_none(abs(err)),'rmse_k':float(np.sqrt(np.mean(err*err))) if len(err) else None,
                'crps_k':mean_or_none(crps[lead,ch][use]),'ensemble_spread_k':mean_or_none(spread[lead,ch][use])})
        use=score_valid[lead,0];p=probability[lead];e=event[lead];pred=p>=.5
        hits=np.count_nonzero(pred&e&use);union=np.count_nonzero((pred|e)&use)
        bins=np.rint(p*m).astype(int);counts=np.bincount(bins[use],minlength=m+1);positives=np.bincount(bins[use],weights=e[use],minlength=m+1)
        events.append({'lead_minutes':15*(lead+1),'count':int(use.sum()),'event_pixels':int((e&use).sum()),
            'brier':mean_or_none(((p-e)**2)[use]),'csi':float(hits/union) if union else None,
            'fss':{str(w):fss(pred,e,use,w) for w in FSS_WINDOWS},'reliability':reliability(p,e,use),
            'probability_counts':counts.tolist(),'positive_counts':positives.tolist()})
        certain=use&(confidence[lead]>=.8)&np.isfinite(advection[lead,0])
        new=minimum_area(e&(advection[lead,0]>=245)&certain)
        candidate=certain&(advection[lead,0]>=245)
        initiation.append({'lead_minutes':15*(lead+1),'confident_comparison_pixels':int(certain.sum()),
            'uncertain_advection_observed_pixels':int((observed[lead,0]&~certain).sum()),'observed_event_pixels':int(new.sum()),
            'brier_on_confident_nonadvected_area':mean_or_none(((p-new)**2)[candidate])})
        obj.append({'lead_minutes':15*(lead+1),**object_scores(average[lead,0],truth[lead,0],use)})
    return {'count':int(observed.sum()),'member_count':m,'metadata':case_metadata,'fields':records,'events':events,'initiation':initiation,'objects':obj}


def fit_event_calibrator(probabilities,events,valid,partition,weights=None):
    if partition!='validation':raise ValueError('Probability calibration is validation-only')
    p=np.asarray(probabilities,float);e=np.asarray(events,float);valid=np.asarray(valid,bool)&np.isfinite(p)&np.isfinite(e)
    weight=np.ones_like(p) if weights is None else np.asarray(weights,float);valid &= weight>0
    p=p[valid];e=e[valid];weight=weight[valid]
    positive=float((e*weight).sum());negative=float(((1-e)*weight).sum())
    result={'slope':1.,'intercept':0.,'partition':'validation','positive_weight':positive,'negative_weight':negative,
            'status':'unassessed_single_class','regularization':.01}
    if positive<=0 or negative<=0:return result
    logit=special.logit(np.clip(p,1e-4,1-1e-4))
    def objective(theta):
        slope=np.exp(theta[0]);z=slope*logit+theta[1]
        return float((weight*(np.logaddexp(0,z)-e*z)).sum()/weight.sum()+.01*(theta[0]**2+theta[1]**2))
    fit=optimize.minimize(objective,np.zeros(2),method='L-BFGS-B',bounds=[(-4,4),(-8,8)])
    if not fit.success:result['status']='unassessed_optimizer_failure';return result
    result.update(slope=float(np.exp(fit.x[0])),intercept=float(fit.x[1]),status='fitted')
    return result


def apply_calibrator(probability,calibrator):
    if calibrator['status']!='fitted':return np.asarray(probability).copy()
    return special.expit(calibrator['slope']*special.logit(np.clip(probability,1e-4,1-1e-4))+calibrator['intercept'])


def day_bootstrap(case_scores,seed=42,replicates=1000):
    days={}
    for row in case_scores:
        vals=[x['mae_k'] for x in row['fields'] if x['mae_k'] is not None]
        if vals:days.setdefault(row['metadata']['issue_utc'][:10],[]).append(float(np.mean(vals)))
    if len(days)<2:return {'status':'unassessed_fewer_than_two_days','days':len(days),'mae_ci95_k':None}
    values=np.array([np.mean(v) for v in days.values()]);rng=np.random.default_rng(seed)
    means=values[rng.integers(len(values),size=(replicates,len(values)))].mean(1)
    return {'status':'assessed','days':len(days),'mae_ci95_k':np.percentile(means,[2.5,97.5]).tolist(),'method':'equal-day block bootstrap of case-mean MAE'}
