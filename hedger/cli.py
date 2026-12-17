"""Run and evaluate synthetic hedging experiments."""
from pathlib import Path
import argparse
from .config import Config
from .evaluation import run_experiments, paired_bootstrap


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ('run', 'evaluate'):
        command = sub.add_parser(name)
        command.add_argument('--config', default='configs/default.json')
        command.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
        command.add_argument(
            '--out',
            default='.',
            help='Output root; separate directories preserve delivered results'
        )
        if name == 'run':
            command.add_argument('--reuse', action='store_true')
    args = parser.parse_args(argv)
    try:
        config = Config.load(args.config)
        root = Path(args.out)
        if len(set(args.seeds)) != len(args.seeds) or any((s < 0 for s in args.seeds)):
            raise ValueError('Training seeds must be distinct nonnegative integers')
        if args.command == 'evaluate':
            for kind, regime in [
                ('residual', 'mixed'),
                ('direct', 'mixed'),
                ('frozen_vol', 'mixed'),
                ('residual', 'gbm')
            ]:
                for seed in args.seeds:
                    path = root / 'checkpoints' / f'{kind}_{regime}_seed{seed}.pt'
                    if not path.exists():
                        raise FileNotFoundError(f'Evaluation requires saved checkpoint: {path}')
        run_experiments(config, args.seeds, root=root, reuse=args.command == 'evaluate' or args.reuse)
        paired_bootstrap(root)
    except (ValueError, RuntimeError, FileNotFoundError) as error:
        parser.exit(2, f'Error: {error}\n')
if __name__ == '__main__':
    main()
