"""Atomic, contract-bound checkpoints and exact stochastic resume state."""
import hashlib
import os
from pathlib import Path
import random
import shutil
import numpy as np
import torch
from .contracts import atomic_json,digest


class CheckpointContractError(ValueError):pass
class RepresentationGateError(ValueError):pass


def file_hash(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def source_hash():
    return digest({p.name:file_hash(p) for p in sorted(Path(__file__).parent.glob('*.py'))})


def rng_state():
    return {'python':random.getstate(),'numpy':np.random.get_state(),'torch':torch.get_rng_state(),
            'cuda':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state):
    random.setstate(state['python']);np.random.set_state(state['numpy']);torch.set_rng_state(state['torch'].cpu())
    if state['cuda'] and torch.cuda.is_available():torch.cuda.set_rng_state_all([s.cpu() for s in state['cuda']])


def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)


class OutputBudget:
    def __init__(self,config):
        self.root=Path(config.run_root).resolve();self.root.mkdir(parents=True,exist_ok=True)
        if self.root.is_symlink() or self.root.is_junction():raise ValueError('Output root cannot be a link')
        self.maximum=config.output_max_bytes;self.reserve=config.output_reserve_bytes
    def check(self,path,incoming_bytes):
        path=Path(path).resolve()
        if not path.is_relative_to(self.root):raise ValueError('Artifact outside owned output root')
        total=sum(p.stat().st_size for p in self.root.rglob('*') if p.is_file())
        old=path.stat().st_size if path.exists() else 0
        if total-old+incoming_bytes>self.maximum:raise OSError('New output quota exceeded; no unrelated artifacts are evicted')
        if shutil.disk_usage(self.root).free-incoming_bytes<self.reserve:raise OSError('Output free-space reserve would be violated')


def save_checkpoint(path,payload,contract,budget=None):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix(path.suffix+'.tmp')
    try:
        if budget:budget.check(path,128*1024**2)
        torch.save({'contract':contract,'contract_hash':digest(contract),**payload},temp)
        if budget:budget.check(path,temp.stat().st_size)
        os.replace(temp,path)
    finally:
        if temp.exists():temp.unlink()
    sha=file_hash(path);atomic_json(path.with_suffix('.sha256.json'),{'sha256':sha,'contract_hash':digest(contract)})
    return sha


def _is_valid_sha256(value):
    return isinstance(value,str) and len(value)==64 and all(c in '0123456789abcdef' for c in value)


def load_checkpoint(path,expected_contract=None):
    path=Path(path)
    receipt=path.with_suffix('.sha256.json')
    if receipt.exists():
        import json
        if json.loads(receipt.read_text())['sha256']!=file_hash(path):raise CheckpointContractError('Checkpoint checksum mismatch')
    # Only checkpoints produced by this trusted local pipeline are accepted.
    p=torch.load(path,map_location='cpu',weights_only=False)
    if digest(p['contract'])!=p['contract_hash']:raise CheckpointContractError('Corrupt checkpoint contract')
    implementation=p['contract'].get('implementation_hash')
    is_frozen_vae=(expected_contract is None and p['contract'].get('kind')=='conditional_vae_v1' and _is_valid_sha256(implementation))
    if implementation is not None and implementation!=source_hash() and not is_frozen_vae:
        raise CheckpointContractError('Preprocessing/model implementation changed; use a compatible checkpoint or a new run')
    if expected_contract is not None and digest(expected_contract)!=p['contract_hash']:
        raise CheckpointContractError('Incompatible checkpoint/data/normalization contract')
    return p