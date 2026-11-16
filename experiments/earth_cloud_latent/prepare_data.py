import argparse
from earthcloud.data import config_load, prepare

if __name__ == '__main__':
    p = argparse.ArgumentParser(description='Prepare calibrated India-wide INSAT training frames.')
    p.add_argument('--config', default=None)
    p.add_argument('--limit', type=int, default=None, help='Explicitly labelled smoke cache only')
    args = p.parse_args()
    prepare(config_load(args.config), args.limit)
