import argparse
import json
from pathlib import Path
from earthcloud.data import config_load
from earthcloud.evaluate import evaluate_run

if __name__ == '__main__':
    p = argparse.ArgumentParser(description='Evaluate completed Earth/cloud runs on held-out dates.')
    p.add_argument('--config')
    p.add_argument('--run', default='experiment_v1')
    args = p.parse_args()
    cfg = config_load(args.config)
    manifest = json.loads((Path(cfg['cache_dir'])/'manifest.json').read_text())
    evaluate_run(cfg, manifest, Path(cfg['runs_dir'])/args.run)
