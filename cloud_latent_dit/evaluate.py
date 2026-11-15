"""Streamed validation and frozen historical checks with bounded retained cases."""
from pathlib import Path
from dataclasses import replace
import json
import numpy as np
from .contracts import atomic_json,digest,Normalization
from .checkpoint import load_checkpoint,file_hash,OutputBudget
from .train_dit import require_representation
from .learning_data import make_reader,frozen_cases
from .sequences import read_targets,PastReader
from .context import build_inputs
from .background import BackgroundProvider
from .predict import forecast
from .metrics import score_fields,fit_event_calibrator,apply_calibrator,day_bootstrap,FSS_WINDOWS

METRIC_CONTRACT={'version':'cloud-fields-v1','cold_threshold_k':245.,'minimum_area':4,'fss_windows':list(FSS_WINDOWS),
                 'new_cold':'truth cold and confident advected past warm; connected area >=4','advection_threshold':.8}


def freeze_evaluation(run_dir,checkpoint,evaluation_config):
    if not checkpoint:raise ValueError('A selected checkpoint is required')
    saved=load_checkpoint(checkpoint)
    if saved.get('pilot'):raise ValueError('Cannot freeze a pilot for skill evaluation')
    require_representation(saved['vae'])
    if evaluation_config['manifest_hash']!=saved['contract']['manifest']:raise ValueError('Evaluation manifest mismatch')
    calibration_path=Path(checkpoint).parent/'calibration.json'
    if not calibration_path.exists():raise ValueError('Run validation evaluation to fit or explicitly assess calibration before freezing')
    calibration=json.loads(calibration_path.read_text())
    if calibration.get('scope')!=evaluation_config.get('scope'):raise ValueError('Calibration and frozen evaluation scope differ')
    if calibration['checkpoint_sha256']!=file_hash(checkpoint):raise ValueError('Calibration belongs to another model')
    receipt={'checkpoint_sha256':file_hash(checkpoint),'normalization_hash':digest(saved['vae']['normalization']),
        'evaluation':evaluation_config,'metrics':METRIC_CONTRACT,'calibration':calibration,'calibration_hash':digest(calibration)}
    receipt['sha256']=digest(receipt);path=Path(run_dir)/'evaluation_receipt.json'
    if path.exists() and json.loads(path.read_text())!=receipt:raise ValueError('Existing evaluation freeze differs; use a new run ID')
    atomic_json(path,receipt)
    return {'receipt':str(path),'sha256':receipt['sha256']}


def verify_receipt(path,checkpoint,manifest,members,seed,scope=None):
    receipt=json.loads(Path(path).read_text());sha=receipt.pop('sha256')
    if digest(receipt)!=sha:raise ValueError('Corrupt evaluation receipt')
    if receipt['checkpoint_sha256']!=file_hash(checkpoint):raise ValueError('Frozen checkpoint changed')
    evaluation=receipt['evaluation']
    if evaluation['manifest_hash']!=manifest.sha256 or evaluation['members']!=members or evaluation['seed']!=seed:
        raise ValueError('Manifest/member/seed differs from frozen evaluation')
    if scope is not None and evaluation.get('scope')!=scope:raise ValueError('Evaluation scope differs from frozen settings')
    if receipt['metrics']!=METRIC_CONTRACT:raise ValueError('Metric definitions changed after freeze')
    return sha


def evaluate(config,manifest,checkpoint,run_dir,partition='validation',case_count=64,members=16,seed=42,freeze_receipt=None,scope='site'):
    if partition=='train':raise ValueError('Evaluation must use validation or a frozen comparison partition')
    if scope not in ('site','regional'):raise ValueError('Unknown evaluation scope')
    saved=load_checkpoint(checkpoint);require_representation(saved['vae']);receipt_hash=None
    if partition!='validation':
        if not freeze_receipt:raise ValueError('Freeze model and metric settings before comparison evaluation')
        receipt_hash=verify_receipt(freeze_receipt,checkpoint,manifest,members,seed,scope)
    if members<16 and members!=4:raise ValueError('Use >=16 members for reported scores, or explicitly four for a pilot assessment')
    run_dir=Path(run_dir);run_dir.mkdir(parents=True,exist_ok=True);reader=make_reader(manifest,config,{partition},receipt_hash)
    case_config=replace(config,sampling='site' if scope=='site' else 'regional')
    cases=frozen_cases(manifest,case_config,run_dir,partition,case_count,reader,seed)
    cases=sorted(cases,key=lambda c:(c.issue_utc,c.window.y0,c.window.x0));inspection=sorted(set(np.linspace(0,len(cases)-1,min(5,len(cases))).astype(int).tolist()))
    atomic_json(run_dir/'inspection_cases.json',{'indices':inspection,'case_ids':[cases[i].id for i in inspection],'declared_before_payload_evaluation':True})
    budget=OutputBudget(config);output=run_dir/'metrics.jsonl'
    if output.exists():raise ValueError('Evaluation output already exists; choose a new run ID instead of mixing runs')
    stats=Normalization(**saved['vae']['normalization']);scores=[];baseline_rows=[];retained=[];counts=np.zeros((20,members+1));positives=counts.copy()
    for index,case in enumerate(cases):
        result=forecast(checkpoint,manifest,case.issue_utc,case.window,members,seed,freeze_receipt,strict_evaluation=True)
        truth,valid=read_targets(reader,case,config.target_pixels)
        inputs=build_inputs(case,PastReader(reader,case),BackgroundProvider(config,stats),stats,config)
        metadata={'scope':scope,'case_id':case.id,'issue_utc':case.issue_utc.isoformat(),'partition':partition,'sensors':sorted({s.sensor for s in case.targets if s.observed}),
            'origin':[case.window.y0,case.window.x0]}
        score=score_fields(result.members_k,truth,valid,inputs.advection_k,inputs.advection_confidence,metadata)
        site_scores=None;legacy_metadata=None
        if scope=='site':
            from .legacy import forecast_legacy
            legacy,legacy_metadata=forecast_legacy(case,reader)
            site_scores=score_site_fields(result.members_k,truth,valid,inputs.advection_k,inputs.advection_confidence,metadata,legacy)
            score=site_scores['diffusion']
        for lead,row in enumerate(score['events']):counts[lead]+=row['probability_counts'];positives[lead]+=row['positive_counts']
        n=config.target_pixels;a=(config.context_pixels-n)//2
        last=inputs.history_k[-1,:,a:a+n,a:a+n];last_valid=inputs.history_valid[-1,:,a:a+n,a:a+n]
        persistence=np.broadcast_to(np.where(last_valid,last,np.nan),truth.shape)
        advection=np.where(inputs.advection_valid,inputs.advection_k,np.nan)
        baselines={name:score_fields(field[None],truth,valid,advection,inputs.advection_confidence,metadata)
                   for name,field in [('persistence',persistence),('optical_flow',advection)]}
        if scope=='site':
            for name,field in [('persistence',persistence),('optical_flow',advection)]:
                baselines[name]=score_site_fields(field[None],truth,valid,advection,inputs.advection_confidence,metadata)['diffusion']
            baselines['legacy_cnn_first_12_leads']=site_scores['legacy_cnn']
        serialized=json.dumps({'forecast':score,'baselines':baselines,'legacy_provenance':legacy_metadata},allow_nan=False)+'\n'
        budget.check(output,(output.stat().st_size if output.exists() else 0)+len(serialized.encode()))
        with output.open('a',encoding='utf-8') as f:f.write(serialized)
        # Retain only compact field summaries in memory for bootstrap intervals.
        scores.append({'metadata':metadata,'fields':score['fields']});baseline_rows.append({k:v['fields'] for k,v in baselines.items()})
        if index in inspection:
            dest=run_dir/f'inspection_{index:04d}.npz'
            try:
                budget.check(dest,result.members_k.nbytes+truth.nbytes+valid.nbytes)
                np.savez_compressed(dest,members_k=result.members_k,truth_k=truth,truth_valid=valid,seeds=result.seeds)
                retained.append(str(dest))
            except OSError:retained.append({'case_id':case.id,'retained':False,'reason':'storage quota'})
        print(json.dumps({'evaluation_case':index+1,'total':len(cases),'observed_pixels':score['count']}),flush=True)
    calibrators=[];probabilities=np.arange(members+1)/members
    if partition=='validation':
        for lead in range(20):
            observed=np.divide(positives[lead],counts[lead],out=np.zeros(members+1),where=counts[lead]>0)
            calibrators.append(fit_event_calibrator(probabilities,observed,counts[lead]>0,'validation',counts[lead]))
        calibration={'checkpoint_sha256':file_hash(checkpoint),'validation_case_hash':digest([c.id for c in cases]),'members':members,'seed':seed,'scope':scope,'per_lead':calibrators}
        atomic_json(Path(checkpoint).parent/'calibration.json',calibration)
    else:calibrators=json.loads(Path(freeze_receipt).read_text())['calibration']['per_lead']
    calibration_scores=[]
    for lead,c in enumerate(calibrators):
        p=apply_calibrator(probabilities,c);total=counts[lead].sum()
        error=positives[lead]*(1-p)**2+(counts[lead]-positives[lead])*p*p
        calibration_scores.append({'lead_minutes':15*(lead+1),'calibrated_brier':float(error.sum()/total) if total else None,'calibration_status':c['status']})
    report={'scope':scope,'partition':partition,'case_count':len(cases),'days':len({c.issue_utc.date() for c in cases}),'members':members,
        'probabilistic_status':'pilot_four_members' if members==4 else 'measured','metrics_file':str(output),'bootstrap':day_bootstrap(scores,seed),
        'calibrated_event_scores':calibration_scores,'physical_ensemble_recalibrated':False,'inspection_members':retained,
        'checkpoint_sha256':file_hash(checkpoint),'receipt_hash':receipt_hash,
        'limitations':['Single-day/single-sensor later checks do not establish seasonal skill.','All truth counts are independent of flow confidence; forecast-missing counts are explicit.']}
    atomic_json(run_dir/'evaluation_report.json',report);return report


def score_site_fields(members,truth,valid,advection,confidence,metadata,legacy=None,output_pixels=64):
    n=output_pixels;h,w=truth.shape[-2:];ay=(h-n)//2;ax=(w-n)//2
    if n>min(h,w):raise ValueError('Site scoring crop exceeds forecast')
    crop=lambda x:x[...,ay:ay+n,ax:ax+n]
    result={'diffusion':score_fields(crop(members),crop(truth),crop(valid),crop(advection),crop(confidence),{**metadata,'scored_shape':[n,n]})}
    if legacy is not None:
        if legacy.shape!=(12,3,n,n):raise ValueError('Legacy CNN must have twelve site-aligned leads')
        result['legacy_cnn']=score_fields(legacy[None],crop(truth)[:12],crop(valid)[:12],crop(advection)[:12],crop(confidence)[:12],
            {**metadata,'scored_shape':[n,n],'lead_coverage_minutes':[15,180]})
    return result
