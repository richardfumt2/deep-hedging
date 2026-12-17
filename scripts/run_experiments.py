from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
from dataclasses import replace
from hedger.config import Config
from hedger.evaluation import run_experiments, paired_bootstrap
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/default.json')
    parser.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    parser.add_argument('--updates', type=int)
    parser.add_argument('--reuse', action='store_true')
    args = parser.parse_args()
    config = Config.load(args.config)
    if args.updates is not None:
        config = replace(config, updates=args.updates)
    run_experiments(config, args.seeds, reuse=args.reuse)
    paired_bootstrap()
