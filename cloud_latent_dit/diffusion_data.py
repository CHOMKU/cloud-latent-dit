"""Frozen representation cache with independent causal condition and target paths."""
from dataclasses import asdict
import torch
from .contracts import Normalization
from .checkpoint import source_hash
from .learning_data import verify_dependencies,RefreshedCases
from .sequences import PastReader,read_targets
from .background import BackgroundProvider
from .context import build_inputs
from .conditioning import ConditionBatch,encode_condition


class DiffusionData(RefreshedCases):
    def __init__(self,cases,reader,config,stats,vae,latent_stats,encoder_hash):
        super().__init__(cases,reader,config);self.stats=stats
        self.vae=vae;self.latent_stats=latent_stats;self.encoder_hash=encoder_hash
    def __len__(self):return len(self.cases)
    def __getitem__(self,index):
        case=self.case_at(index);cfg=self.config;device=next(self.vae.parameters()).device
        key={'kind':'latent_sequence_v3','implementation':source_hash(),'case':case.id,'manifest':self.reader.manifest.sha256,'encoder':self.encoder_hash,
             'normalization':asdict(self.stats),'latent_stats':self.latent_stats,'config':cfg.to_dict()}
        def produce(path):
            inputs=build_inputs(case,PastReader(self.reader,case),BackgroundProvider(cfg,self.stats),self.stats,cfg)
            condition=encode_condition(inputs,self.vae,self.stats,self.latent_stats)
            truth,valid=read_targets(self.reader,case,cfg.target_pixels)
            n=cfg.target_pixels;a=(cfg.context_pixels-n)//2
            cv=lambda x:torch.as_tensor(x,device=device).unsqueeze(0)
            bg=cv(inputs.background_k[...,a:a+n,a:a+n]);conf=cv(inputs.background_confidence[...,a:a+n,a:a+n]);geo=cv(inputs.geo[...,a:a+n,a:a+n])
            mean=torch.tensor(self.latent_stats['mean'],device=device).view(1,8,1,1)
            scale=torch.tensor(self.latent_stats['scale'],device=device).view(1,8,1,1)
            latent=[];masks=[]
            with torch.no_grad():
                for z,m in zip(truth,valid):
                    p=self.vae.encode(cv(z),cv(m),bg,conf,geo)
                    latent.append(torch.where(p.valid,(p.mean-mean)/scale,torch.zeros_like(p.mean)))
                    masks.append(p.valid)
            cond_dict={k:(v.cpu() if isinstance(v,torch.Tensor) else v) for k,v in vars(condition).items()}
            payload={'condition':cond_dict,'latent':torch.stack(latent,1).cpu(),
                     'valid':torch.stack(masks,1).cpu(),'input_ids':list(inputs.input_frame_ids),'target_ids':[s.observed.id for s in case.targets if s.observed]}
            torch.save(payload,path)
        path=self.reader.cache.get_or_create(key,produce)
        payload=torch.load(path,map_location=device,weights_only=True)
        verify_dependencies(self.reader,payload['input_ids']+payload['target_ids'])
        return payload['latent'],payload['valid'],ConditionBatch(**payload['condition'])