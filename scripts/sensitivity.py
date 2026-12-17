from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
import torch
from hedger.training import load_actor
from hedger.market import simulate
from hedger.environment import rollout


def run(root=Path('.')):
    root = Path(root)
    records = []
    models = []
    for seed in [0, 1, 2]:
        model, config, _ = load_actor(root / f'checkpoints/residual_mixed_seed{seed}.pt')
        models.append(model)
    torch.set_num_threads(config.threads)
    paths = simulate(config, config.test_paths, 900003, 'jump')
    for bps in [0, 5, 10, 25, 50]:
        with torch.no_grad():
            base = rollout('delta', config, paths, cost=bps / 10000)
            for seed, model in enumerate(models):
                out = rollout(model, config, paths, cost=bps / 10000)
                records.append({
                    'cost_bps': bps,
                    'seed': seed,
                    'delta_variance': base.pnl.var().item(),
                    'rl_variance': out.pnl.var().item(),
                    'rl_mean_cost': out.costs.mean().item(),
                    'delta_mean_cost': base.costs.mean().item(),
                    'variance_reduction_pct': 100 * (1 - out.pnl.var().item() / base.pnl.var().item()),
                    'note': 'No retraining. Policies were trained at 10 bps only.'
                })
    pd.DataFrame(records).to_csv(root / 'results/cost_sensitivity.csv', index=False)
if __name__ == '__main__':
    run()
