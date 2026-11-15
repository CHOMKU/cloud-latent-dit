"""Actual-update-matched regional, site-only and conditioning comparisons."""
from dataclasses import replace
from pathlib import Path
import json
from .contracts import atomic_json
from .checkpoint import load_checkpoint,file_hash,RepresentationGateError
from .train_vae import train_vae
from .train_dit import train_dit


def comparison_matrix(config):
    return [{'name':'regional','sampling':'regional','use_flow':True,'use_background':True,'contrastive_weight':.01},
            {'name':'site_only','sampling':'site','use_flow':True,'use_background':True,'contrastive_weight':.01},
            {'name':'regional_no_flow','sampling':'regional','use_flow':False,'use_background':True,'contrastive_weight':.01},
            {'name':'regional_no_background','sampling':'regional','use_flow':True,'use_background':False,'contrastive_weight':0.}]


def declare_budget(regional_dir):
    root=Path(regional_dir);vae=load_checkpoint(root/'vae_last.pt');dit=load_checkpoint(root/'dit_last.pt')
    if dit.get('pilot'):raise ValueError('A pilot cannot establish comparison training budgets')
    budget={'vae_optimizer_updates':vae['update'],'dit_optimizer_updates':dit['update'],'vae_checkpoint_sha256':file_hash(root/'vae_last.pt'),
            'dit_checkpoint_sha256':file_hash(root/'dit_last.pt'),'selection':'validation within identical actual optimizer-update budgets'}
    path=root/'comparison_budget.json'
    if path.exists() and json.loads(path.read_text())!=budget:raise ValueError('Existing comparison budget differs')
    atomic_json(path,budget);return budget


def train_comparisons(config,manifest,regional_dir,case_count=1024,validation_count=64):
    budget=declare_budget(regional_dir);results=[]
    for spec in comparison_matrix(config)[1:]:
        name=spec['name'];settings={k:v for k,v in spec.items() if k!='name'}
        cfg=replace(config,**settings,patience=0,vae_max_updates=budget['vae_optimizer_updates'],dit_max_updates=budget['dit_optimizer_updates'])
        directory=Path(config.run_root)/name;directory.mkdir(parents=True,exist_ok=True)
        checkpoint=directory/'vae_last.pt'
        vae=train_vae(cfg,manifest,directory,resume=checkpoint if checkpoint.exists() else None,case_count=case_count,validation_count=validation_count)
        frozen=directory/'vae_frozen.pt'
        if not frozen.exists():
            results.append({'name':name,'status':'representation_gate_failed','vae':vae});continue
        dit=train_dit(cfg,manifest,frozen,directory,resume=(directory/'dit_last.pt') if (directory/'dit_last.pt').exists() else None,
                      case_count=case_count,validation_count=validation_count)
        results.append({'name':name,'status':'trained_unassessed','vae':vae,'dit':dit})
        atomic_json(Path(regional_dir)/'comparison_training.json',results)
    return results
