import argparse
import json
from pathlib import Path
from earthcloud.data import config_load
from earthcloud.train import run_experiment

if __name__ == '__main__':
    p = argparse.ArgumentParser(description='Train Earth/cloud representations from prepared India-wide data.')
    p.add_argument('--config')
    p.add_argument('--run', default='experiment_v1')
    p.add_argument('--smoke-steps', type=int)
    p.add_argument('--seeds', type=int, nargs='+')
    p.add_argument('--no-ablation', action='store_true')
    p.add_argument('--epochs', type=int, help='Override both stages for explicit exploratory runs')
    args = p.parse_args()
    cfg = config_load(args.config)
    if args.epochs:
        cfg.update(pretrain_epochs=args.epochs, split_epochs=args.epochs)
    manifest = json.loads((Path(cfg['cache_dir'])/'manifest.json').read_text())
    result = run_experiment(cfg, manifest, Path(cfg['runs_dir'])/args.run, args.seeds, args.smoke_steps, not args.no_ablation)
    print(json.dumps(result, indent=2))
