"""Representation fitting and a strict, independently scored reconstruction gate."""
from dataclasses import asdict
from pathlib import Path
import json
import time
import numpy as np
from scipy import ndimage
import torch
from torch.nn import functional as F
from .contracts import Normalization,atomic_json,digest
from .checkpoint import save_checkpoint,load_checkpoint,seed_all,rng_state,restore_rng,source_hash,OutputBudget,RepresentationGateError
from .learning_data import make_reader,frozen_cases,fit_normalization,RepresentationData,tensor_example
from .vae import CloudVAE,latent_valid_mask
from .representation_loss import representation_loss,EmptyObservationError


def object_counts(prediction,truth,valid):
    total=retained=0
    for p,t,m in zip(prediction.reshape(-1,*prediction.shape[-2:]),truth.reshape(-1,*truth.shape[-2:]),valid.reshape(-1,*valid.shape[-2:])):
        labels,n=ndimage.label((t<245)&m);found,_=ndimage.label((p<245)&m)
        for i in range(1,n+1):
            target=labels==i;area=int(target.sum())
            if area<4:continue
            total+=1
            for j in np.unique(found[target]):
                if j==0:continue
                obj=found==j;iou=np.count_nonzero(obj&target)/np.count_nonzero(obj|target)
                if iou>=.5:retained+=1;break
    return total,retained


def reconstruction_gate(prediction,truth,valid):
    valid=np.asarray(valid,bool)&np.isfinite(truth)
    failed_predictions=valid&~np.isfinite(prediction)
    nonfinite_count=int(failed_predictions.sum())
    err=np.abs(prediction-truth);counts=valid.sum(axis=(0,2,3));mae=[];tails=[]
    for ch in range(3):
        values=err[:,ch][valid[:,ch]];mae.append(float(values.mean()) if len(values) and np.isfinite(values).all() else None)
        tails.append(float(np.percentile(values,95)) if len(values) and np.isfinite(values).all() else None)
    total,kept=object_counts(prediction[:,0],truth[:,0],valid[:,0]);recall=kept/total if total else None
    assessed=all(x is not None for x in mae) and total>0
    passed=assessed and all(x<=1. for x in mae) and recall>=.9
    return {'passed':bool(passed),'status':'passed' if passed else 'failed' if assessed or nonfinite_count else 'unassessed',
            'nonfinite_predictions_on_observed_pixels':nonfinite_count,
            'mae_k':mae,'p95_absolute_error_k':tails,'channel_counts':counts.tolist(),'object_count':total,
            'objects_retained':kept,'object_recall':recall,'threshold_k':245.,'minimum_object_area':4,'minimum_iou':.5,
            'requirements':{'max_channel_mae_k':1.,'minimum_object_recall':.9}}


def autocast_context(device):
    dtype=torch.bfloat16 if device.type=='cuda' and torch.cuda.is_bf16_supported() else torch.float16
    return torch.autocast(device_type=device.type,dtype=dtype,enabled=device.type=='cuda')


def vae_step(model,batch,update,config):
    p=model.encode(batch['kelvin'],batch['valid'],batch['background'],batch['confidence'],batch['geo'])
    reconstruction=model.decode(p.sample(),batch['background'],batch['confidence'],batch['geo'],batch['sensor'])
    pairs=None
    if config.contrastive_weight>0 and batch['aligned_valid'].any():
        aligned=model.encode(batch['aligned'],batch['aligned_valid'],batch['background'],batch['confidence'],batch['geo'])
        mask=(p.valid&aligned.valid).squeeze(1)
        confidence=F.avg_pool2d(batch['pair_confidence'],4).squeeze(1)
        indices=(mask&(confidence>.8)).nonzero()
        if len(indices)>=2:
            indices=indices[torch.randperm(len(indices),device=indices.device)[:128]];b,y,x=indices.T
            pairs=(model.project(p.mean[b,:,y,x]),model.project(aligned.mean[b,:,y,x]),confidence[b,y,x])
    losses=representation_loss(reconstruction,batch['kelvin'],batch['valid'],p,pairs,
        {'scale':model.channel_scale.flatten().tolist(),'kl':1e-4*min(update/2000,1),'contrastive':config.contrastive_weight})
    losses['prior']=model.prior_loss(batch['background'],batch['confidence'],batch['geo'])
    losses['loss']=losses['loss']+.1*losses['prior']
    return losses


@torch.no_grad()
def validate_vae(model,data,device):
    model.eval();pred=[];truth=[];valid=[]
    for i in range(len(data)):
        b=tensor_example(data[i],device)
        p=model.encode(b['kelvin'],b['valid'],b['background'],b['confidence'],b['geo'])
        r=model.decode(p.mean,b['background'],b['confidence'],b['geo'],b['sensor'])
        pred.append(r.cpu().numpy());truth.append(b['kelvin'].cpu().numpy());valid.append(b['valid'].cpu().numpy())
    model.train()
    return reconstruction_gate(np.concatenate(pred),np.concatenate(truth),np.concatenate(valid))


@torch.no_grad()
def fit_latent_stats(model,data,device,limit=128):
    sums=torch.zeros(8,device=device);squares=sums.clone();count=torch.zeros((),device=device)
    model.eval()
    for i in np.linspace(0,len(data)-1,min(limit,len(data))).astype(int):
        b=tensor_example(data[i],device);p=model.encode(b['kelvin'],b['valid'],b['background'],b['confidence'],b['geo'])
        z=p.mean.float();m=p.valid.float();sums+=(z*m).sum((0,2,3));squares+=(z*z*m).sum((0,2,3));count+=m.sum()
    if count<1:raise RepresentationGateError('No valid training latent support')
    mean=sums/count;scale=(squares/count-mean.square()).clamp_min(1e-4).sqrt()
    return {'mean':mean.cpu().tolist(),'scale':scale.cpu().tolist(),'fit_partition':'train','count':int(count)}


def train_vae(config,manifest,run_dir,resume=None,max_updates=None,case_count=1024,validation_count=64,refresh_training=True):
    run_dir=Path(run_dir);run_dir.mkdir(parents=True,exist_ok=True);seed_all(config.seed)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');torch.set_num_threads(4)
    reader=make_reader(manifest,config,{'train','validation'})
    train_cases=frozen_cases(manifest,config,run_dir,'train',case_count,reader)
    val_cases=frozen_cases(manifest,config,run_dir,'validation',validation_count,reader,config.seed+1)
    stats_path=run_dir/'normalization.json'
    stats=Normalization(**json.loads(stats_path.read_text())) if stats_path.exists() else fit_normalization(train_cases,reader,manifest.sha256)
    if stats.fit_partition!='train' or stats.manifest_hash!=manifest.sha256:raise ValueError('Normalization data contract mismatch')
    atomic_json(stats_path,asdict(stats))
    contract={'kind':'conditional_vae_v1','refresh_training':refresh_training,'config':config.to_dict(),'normalization':asdict(stats),'manifest':manifest.sha256,
              'fit_partition':'train','implementation_hash':source_hash(),'train_cases':digest([c.id for c in train_cases]),'validation_cases':digest([c.id for c in val_cases]),'receptive_field':21}
    train=RepresentationData(train_cases,reader,config,stats);train.refresh=refresh_training;val=RepresentationData(val_cases,reader,config,stats)
    model=CloudVAE(config,stats).to(device);optimizer=torch.optim.AdamW(model.parameters(),lr=config.vae_learning_rate,weight_decay=.01)
    scaler=torch.amp.GradScaler('cuda',enabled=device.type=='cuda' and not torch.cuda.is_bf16_supported())
    update=0;position=0;best=float('inf');best_passing=float('inf');stale=0;skips=0
    if resume:
        saved=load_checkpoint(resume,contract);model.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer'])
        scaler.load_state_dict(saved['scaler']);update=saved['update'];position=saved['position'];best=saved['best'];best_passing=saved.get('best_passing') or float('inf');stale=saved['stale'];restore_rng(saved['rng'])
    cap=config.vae_max_updates if max_updates is None else max_updates;budget=OutputBudget(config);start=time.perf_counter();last_gate=saved.get('gate') if resume else None
    while update<cap:
        optimizer.zero_grad(set_to_none=True);loss_sum=0.;accepted=0;attempts=0
        while accepted<config.accumulation:
            if attempts>config.accumulation*20:raise EmptyObservationError('Too many all-invalid representation examples')
            batch=tensor_example(train[position],device);position+=1;attempts+=1
            try:
                with autocast_context(device):losses=vae_step(model,batch,update,config)
            except EmptyObservationError:skips+=1;continue
            scaler.scale(losses['loss']/config.accumulation).backward();loss_sum+=float(losses['loss'].detach());accepted+=1
        scaler.unscale_(optimizer);norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        scaler.step(optimizer);scaler.update();update+=1
        if update%10==0 or update==cap:
            status={'phase':'vae_training','updates':update,'cap':cap,'loss':loss_sum/accepted,'skipped_empty':skips,
                    'seconds':time.perf_counter()-start,'last_gate':last_gate,'source_hash':source_hash(),'refresh_training':bool(train.refresh),'coverage':train.coverage}
            atomic_json(run_dir/'status_vae.json',status);print(json.dumps(status),flush=True)
        if update%config.validation_every==0 or update==cap:
            last_gate=validate_vae(model,val,device)
            score=np.mean(last_gate['mae_k']) if all(v is not None for v in last_gate['mae_k']) else float('inf')
            improved=np.isfinite(score) and score<best
            if improved:best=float(score);stale=0
            else:stale+=1
            passing_improved=last_gate['passed'] and score<best_passing
            if passing_improved:best_passing=float(score)
            payload={'model':model.state_dict(),'optimizer':optimizer.state_dict(),'scaler':scaler.state_dict(),'rng':rng_state(),
                'update':update,'position':position,'best':best if np.isfinite(best) else None,'stale':stale,'best_passing':best_passing if np.isfinite(best_passing) else None,'gate':last_gate,
                'source_hash':source_hash(),'normalization':asdict(stats),'config':config.to_dict(),'latent_stats':None}
            if last_gate['passed']:payload['latent_stats']=fit_latent_stats(model,train,device)
            save_checkpoint(run_dir/'vae_last.pt',payload,contract,budget)
            if improved:save_checkpoint(run_dir/'vae_best.pt',payload,contract,budget)
            if passing_improved:save_checkpoint(run_dir/'vae_frozen.pt',payload,contract,budget)
            atomic_json(run_dir/'vae_gate.json',last_gate)
            if config.patience>0 and stale>=config.patience:break
    atomic_json(run_dir/'status_vae.json',{'phase':'vae_completed','updates':update,'cap':cap,'gate':last_gate,'coverage':train.coverage,'source_hash':source_hash()})
    return {'updates':update,'gate':last_gate,'checkpoint':str(run_dir/'vae_best.pt'),'seconds':time.perf_counter()-start}


def check_vae(checkpoint,cases,reader,config):
    saved=load_checkpoint(checkpoint);stats=Normalization(**saved['normalization'])
    if saved['contract']['manifest']!=reader.manifest.sha256:raise ValueError('Representation validation manifest mismatch')
    if any(c.partition!='validation' for c in cases):raise ValueError('Representation selection requires validation cases')
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');model=CloudVAE(config,stats).to(device);model.load_state_dict(saved['model'])
    return validate_vae(model,RepresentationData(cases,reader,config,stats),device)
