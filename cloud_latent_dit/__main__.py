"""Regional five-hour cloud forecasting command line."""
from pathlib import Path
import argparse
import json
from .config import Config
from .contracts import atomic_json,jsonable,utc
from .archive import scan_archive,save_manifest,load_manifest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['index','cases','coverage','train-vae','check-vae','pilot','train-dit','predict','evaluate','freeze-evaluation','compare','research'])
    p.add_argument('--config',default='configs/regional_latent_dit.json')
    p.add_argument('--run-id',default='regional')
    p.add_argument('--manifest')
    p.add_argument('--case-count',type=int,default=1024)
    p.add_argument('--validation-count',type=int,default=64)
    p.add_argument('--partition',choices=['train','validation','historical','later'],default='train')
    p.add_argument('--checkpoint');p.add_argument('--vae-checkpoint');p.add_argument('--resume')
    p.add_argument('--max-updates',type=int);p.add_argument('--vae-updates',type=int,default=20);p.add_argument('--dit-updates',type=int,default=20)
    p.add_argument('--members',type=int,default=16);p.add_argument('--seed',type=int,default=42)
    p.add_argument('--regional-only',action='store_true')
    p.add_argument('--scope',choices=['site','regional'],default='site');p.add_argument('--execute',action='store_true')
    p.add_argument('--issue');p.add_argument('--freeze-receipt');p.add_argument('--no-render',action='store_true')
    a=p.parse_args();cfg=Config.load(a.config)
    if not a.run_id or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in a.run_id):p.error('run-id must be a simple name')
    run=Path(cfg.run_root)/a.run_id;run.mkdir(parents=True,exist_ok=True)
    if a.command=='index':
        m=scan_archive(Path(cfg.raw_root),cfg,lambda x:print(json.dumps(x),flush=True));save_manifest(m,run/'manifest.json')
        from collections import Counter
        result={'frames':len(m.frames),'rejected':len(m.rejected),'partitions':dict(Counter(r.partition for r in m.frames)),'manifest_hash':m.sha256}
    else:
        m=load_manifest(a.manifest or Path(cfg.run_root)/'regional/manifest.json')
        if a.command=='research':
            from .research import run_research
            result=run_research(cfg,m,run,a.case_count,a.validation_count,not a.regional_only)
        elif a.command in ('cases','coverage'):
            from .learning_data import make_reader,frozen_cases,case_rows
            reader=make_reader(m,cfg,{a.partition});cases=frozen_cases(m,cfg,run,a.partition,a.case_count,reader)
            result={'count':len(cases),'regions':len({(c.window.y0,c.window.x0) for c in cases}),'years':sorted({r.nominal_utc.year for c in cases for r in c.history}),'leads':cfg.leads}
        elif a.command=='train-vae':
            from .train_vae import train_vae
            result=train_vae(cfg,m,run,a.resume,a.max_updates,a.case_count,a.validation_count)
        elif a.command=='check-vae':
            if not a.checkpoint:p.error('--checkpoint is required')
            from .train_vae import check_vae
            from .learning_data import make_reader,frozen_cases
            reader=make_reader(m,cfg,{'validation'});cases=frozen_cases(m,cfg,run,'validation',a.validation_count,reader,cfg.seed+1)
            result=check_vae(a.checkpoint,cases,reader,cfg);atomic_json(run/'vae_gate_recheck.json',result)
        elif a.command=='pilot':
            from .train_dit import run_pilot
            result=run_pilot(cfg,m,run,a.vae_updates,a.dit_updates)
        elif a.command=='train-dit':
            if not a.vae_checkpoint:p.error('--vae-checkpoint is required')
            from .train_dit import train_dit
            result=train_dit(cfg,m,a.vae_checkpoint,run,a.resume,a.max_updates,a.case_count,a.validation_count)
        elif a.command=='predict':
            if not a.checkpoint or not a.issue:p.error('--checkpoint and timezone-aware --issue are required')
            from .predict import forecast
            from .sampling import site_window
            from .export import export_site
            eligible=[r for r in m.frames if r.available_utc<=utc(a.issue)]
            if not eligible:raise ValueError('No observation available by requested issue')
            grid=m.grids[max(eligible,key=lambda r:r.mid_utc).grid_sha256]
            prediction=forecast(a.checkpoint,m,utc(a.issue),site_window(grid,cfg),a.members,a.seed,freeze_receipt=a.freeze_receipt)
            result=export_site(prediction,run/'forecast',not a.no_render)
        elif a.command=='freeze-evaluation':
            from .evaluate import freeze_evaluation
            result=freeze_evaluation(run,a.checkpoint,{'manifest_hash':m.sha256,'members':a.members,'seed':a.seed,'leads':20,'fss_windows':[1,3,5,9],'cold_threshold_k':245.,'minimum_area':4,'scope':a.scope})
        elif a.command=='evaluate':
            from .evaluate import evaluate
            result=evaluate(cfg,m,a.checkpoint,run,a.partition,a.case_count,a.members,a.seed,a.freeze_receipt,a.scope)
        else:
            from .experiments import comparison_matrix,train_comparisons
            result=train_comparisons(cfg,m,run,a.case_count,a.validation_count) if a.execute else comparison_matrix(cfg);atomic_json(run/'comparison_matrix.json',result)
    print(json.dumps(jsonable(result),indent=2,allow_nan=False),flush=True)


if __name__=='__main__':main()
