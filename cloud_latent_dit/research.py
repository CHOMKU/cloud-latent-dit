"""Sequential, resumable research stages; a failed representation stops the run."""
from datetime import datetime,timezone
from pathlib import Path
import json,os
from .config import Config
from .contracts import atomic_json
from .checkpoint import source_hash,load_checkpoint
from .train_vae import train_vae
from .train_dit import train_dit
from .evaluate import evaluate,freeze_evaluation
from .experiments import train_comparisons
from .predict import forecast
from .sampling import site_window
from .sequences import issue_clock
from .export import export_site


def run_research(config,manifest,run_dir,case_count=1024,validation_count=64,comparisons=True):
    root=Path(run_dir);root.mkdir(parents=True,exist_ok=True)
    def verified(path,field):
        if not path.exists():return False
        record=json.loads(path.read_text())
        return bool(record.get(field)) and record.get('source_hash')==source_hash()
    software_ok=verified(Path(config.run_root)/'implementation/verification.json','implementation_verified')
    pilot_ok=verified(Path(config.run_root)/'pilot_final/pilot_report.json','pilot_verified')
    state={'implementation_verified':software_ok,'pilot_verified':pilot_ok,'representation_gate':'pending','training_state':'starting',
           'evaluation_frozen':False,'comparisons_completed':[],'forecast_skill_assessed':False,'source_hash':source_hash(),
           'manifest_hash':manifest.sha256,'horizon_minutes':300,'leads':20,'pid':os.getpid()}
    def status(**changes):
        state.update(changes,updated_utc=datetime.now(timezone.utc).isoformat());atomic_json(root/'status.json',state)
        print(json.dumps(state,allow_nan=False),flush=True)
    def evaluation_stage(cfg,checkpoint,directory,partition,count,receipt=None):
        report=directory/'evaluation_report.json'
        if report.exists():
            from .checkpoint import file_hash
            saved=json.loads(report.read_text())
            if saved['checkpoint_sha256']!=file_hash(checkpoint):raise ValueError('Existing evaluation uses a different checkpoint; choose a new run ID')
            return saved
        return evaluate(cfg,manifest,checkpoint,directory,partition,count,16,cfg.seed,receipt,'site')
    try:
        atomic_json(root/'run_configuration.json',{'config':config.to_dict(),'case_count_per_refreshed_epoch':case_count,'validation_cases':validation_count,'comparisons_enabled':comparisons})
        frozen=root/'vae_frozen.pt'
        if frozen.exists():
            saved_vae=load_checkpoint(frozen)
            representation={'updates':saved_vae['update'],'gate':saved_vae['gate'],'checkpoint':str(frozen),'reused_frozen_vae':True}
        else:
            status(training_state='vae_training')
            last=root/'vae_last.pt'
            representation=train_vae(config,manifest,root,resume=last if last.exists() else None,case_count=case_count,validation_count=validation_count,refresh_training=False)
        if not frozen.exists():
            status(training_state='representation_improvement_required',representation_gate=representation.get('gate'),representation=representation)
            return state
        status(training_state='dit_training',representation_gate=load_checkpoint(frozen)['gate'])
        last=root/'dit_last.pt'
        diffusion=train_dit(config,manifest,frozen,root,resume=last if last.exists() else None,case_count=case_count,validation_count=validation_count)
        checkpoint=root/'dit_best.pt';status(training_state='validation_evaluation',diffusion=diffusion)
        validation=evaluation_stage(config,checkpoint,root/'validation_evaluation','validation',validation_count)
        settings={'manifest_hash':manifest.sha256,'members':16,'seed':config.seed,'leads':20,'fss_windows':[1,3,5,9],'cold_threshold_k':245.,'minimum_area':4,'scope':'site'}
        receipt=freeze_evaluation(root/'frozen_evaluation',checkpoint,settings)['receipt']
        status(training_state='historical_evaluation',evaluation_frozen=True)
        historical=evaluation_stage(config,checkpoint,root/'historical_evaluation','historical',validation_count,receipt)
        status(training_state='later_single_day_evaluation')
        later=evaluation_stage(config,checkpoint,root/'later_evaluation','later',min(validation_count,16),receipt)
        status(training_state='site_forecast_export',forecast_skill_assessed=True)
        latest=max(manifest.frames,key=lambda r:r.available_utc);issue=issue_clock(latest.available_utc)
        product=forecast(checkpoint,manifest,issue,site_window(manifest.grids[latest.grid_sha256],config),16,config.seed,receipt)
        output=export_site(product,root/'site_forecast')
        atomic_json(root/'regional_research_report.json',{'representation':representation,'diffusion':diffusion,'validation':validation,'historical':historical,
            'later_single_day':later,'latest_archive_issue_utc':issue.isoformat(),'site_forecast':output,'five_hour_latent_dit':True})
        if comparisons:
            status(training_state='matched_budget_comparisons')
            trained=train_comparisons(config,manifest,root,case_count,validation_count)
            for item in trained:
                if item['status']!='trained_unassessed':continue
                candidate=Path(config.run_root)/item['name'];selected=candidate/'dit_best.pt';cfg=Config(**load_checkpoint(selected)['config'])
                evaluation_stage(cfg,selected,candidate/'validation_evaluation','validation',validation_count)
                frozen_receipt=freeze_evaluation(candidate/'frozen_evaluation',selected,settings)['receipt']
                evaluation_stage(cfg,selected,candidate/'historical_evaluation','historical',validation_count,frozen_receipt)
                state['comparisons_completed'].append(item['name']);status(training_state='matched_budget_comparisons')
            state['comparison_training']=trained
        status(training_state='completed',site_forecast=output)
        return state
    except BaseException as exc:
        status(training_state='interrupted' if isinstance(exc,KeyboardInterrupt) else 'error',error_type=type(exc).__name__,error=str(exc))
        raise