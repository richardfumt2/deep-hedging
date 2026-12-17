from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
from .market import simulate
from .environment import rollout
from .training import train, load_actor


def metrics(pnl, costs, turnover):
    pnl = np.asarray(pnl, dtype=float)
    loss = -pnl
    n_tail = max(1, int(np.ceil(0.05 * len(pnl))))
    return {
        'mean_pnl': pnl.mean(),
        'variance': pnl.var(ddof=1),
        'sd': pnl.std(ddof=1),
        'rmse': np.sqrt(np.mean(pnl * pnl)),
        'q05_pnl': np.quantile(pnl, 0.05),
        'es95_loss': np.sort(loss)[-n_tail:].mean(),
        'mean_cost': np.mean(costs),
        'mean_turnover': np.mean(turnover),
        'paths': len(pnl)
    }


def select_band(config):
    validation = simulate(config, config.validation_paths, 700001, 'mixed')
    records = []
    for band in [0.0, 0.025, 0.05, 0.1, 0.15, 0.2]:
        with torch.no_grad():
            out = rollout('band_delta', config, validation, band=band)
        records.append({'band': band, 'validation_variance': out.pnl.var(unbiased=True).item()})
    return (min(records, key=lambda x: x['validation_variance'])['band'], records)


def run_experiments(config, seeds=(0, 1, 2), root='.', reuse=False):
    seeds = tuple(seeds)
    if not seeds or len(set(seeds)) != len(seeds) or any((s < 0 for s in seeds)):
        raise ValueError('Training seeds must be distinct nonnegative integers')
    reserved = {700001, 900001, 900002, 900003, 900004}
    for seed in seeds:
        first, last = (100000 + seed * 10000 + 1, 100000 + seed * 10000 + config.updates)
        if any((first <= value <= last for value in reserved)):
            raise ValueError('Training random-number seeds overlap validation/test seeds')
    torch.set_num_threads(config.threads)
    torch.use_deterministic_algorithms(True)
    root = Path(root)
    (root / 'results').mkdir(exist_ok=True, parents=True)
    config.save(root / 'results' / 'executed_config.json')
    designs = [
        ('Residual-Mixed', 'residual', 'mixed'),
        ('Direct-Mixed', 'direct', 'mixed'),
        ('FrozenVol-Mixed', 'frozen_vol', 'mixed'),
        ('Residual-GBM', 'residual', 'gbm')
    ]
    actors = []
    for label, kind, regime in designs:
        for seed in seeds:
            path = root / 'checkpoints' / f'{kind}_{regime}_seed{seed}.pt'
            if reuse and path.exists():
                actor, old_config, _ = load_actor(path)
                if old_config != config:
                    raise ValueError(f'Config mismatch: {path}')
            else:
                actor, _ = train(config, seed, kind, regime, root)
            actors.append((label, seed, actor))
    band, band_records = select_band(config)
    (root / 'results' / 'band_selection.json').write_text(json.dumps(band_records, indent=2))
    rows = []
    arrays = {}
    baselines = [
        ('Unhedged', 'unhedged'),
        ('Static', 'static'),
        ('Delta', 'delta'),
        ('FixedVol-Delta', 'fixed_vol_delta'),
        ('Band-Delta', 'band_delta')
    ]
    regimes = ['gbm', 'high_vol', 'jump', 'ood_jump']
    for j, regime in enumerate(regimes):
        test_seed = 900001 + j
        paths = simulate(config, config.test_paths, test_seed, regime)
        for label, seed, policy in [(a, -1, b) for a, b in baselines] + actors:
            with torch.no_grad():
                outcome = rollout(policy, config, paths, band=band)
            vals = metrics(outcome.pnl.numpy(), outcome.costs.numpy(), outcome.turnover.numpy())
            rows.append({'regime': regime, 'method': label, 'seed': seed, 'test_seed': test_seed, **vals})
            arrays[f'{regime}__{label}__{seed}'] = outcome.pnl.numpy()
        print(f'Evaluated {regime} on {config.test_paths} shared test paths', flush=True)
    result = pd.DataFrame(rows)
    result.to_csv(root / 'results' / 'metrics_by_seed.csv', index=False)
    np.savez_compressed(root / 'results' / 'test_pnl.npz', **arrays)
    summary = result.groupby(['regime', 'method'], sort=False).agg(
        variance_mean=('variance', 'mean'),
        variance_seed_sd=('variance', 'std'),
        mean_pnl=('mean_pnl', 'mean'),
        sd=('sd', 'mean'),
        mean_cost=('mean_cost', 'mean'),
        es95_loss=('es95_loss', 'mean'),
        turnover=('mean_turnover', 'mean'),
        n_seeds=('seed', 'count')
    ).reset_index()
    for reg in regimes:
        idx = summary.regime == reg
        vdelta = float(summary.loc[idx & (summary.method == 'Delta'), 'variance_mean'].iloc[0])
        summary.loc[
            idx,
            'variance_reduction_vs_delta_pct'
        ] = 100 * (1 - summary.loc[idx, 'variance_mean'] / vdelta)
    summary.to_csv(root / 'results' / 'summary.csv', index=False)
    meta = {
        'data_status': 'All experiments in this directory are synthetic; no empirical stock or option data are used.',
        'seeds': list(seeds),
        'test_seeds': {k: 900001 + i for i, k in enumerate(regimes)},
        'validation_seed': 700001,
        'band': band,
        'excluded_runs': [],
        'algorithm': 'pathwise episodic policy gradient'
    }
    (root / 'results' / 'experiment_manifest.json').write_text(json.dumps(meta, indent=2) + '\n')
    return result


def paired_bootstrap(root='.', replicates=500, seed=4321):
    """Resample common path indices jointly, conditional on the fitted policies.

    The interval measures path uncertainty, not training-seed uncertainty.
    """
    root = Path(root)
    data = np.load(root / 'results' / 'test_pnl.npz')
    rng = np.random.default_rng(seed)
    output = []
    for regime in ['gbm', 'high_vol', 'jump', 'ood_jump']:
        delta = data[f'{regime}__Delta__-1'].astype(float)
        models = np.stack([data[k] for k in data.files if k.startswith(regime + '__Residual-Mixed__')]).astype(float)
        estimates = []
        for _ in range(replicates):
            ix = rng.integers(0, len(delta), len(delta))
            v0 = delta[ix].var(ddof=1)
            v1 = models[:, ix].var(axis=1, ddof=1).mean()
            estimates.append(100 * (1 - v1 / v0))
        output.append({
            'regime': regime,
            'vr_pct': 100 * (1 - models.var(axis=1, ddof=1).mean() / delta.var(ddof=1)),
            'ci_low': float(np.quantile(estimates, 0.025)),
            'ci_high': float(np.quantile(estimates, 0.975)),
            'replicates': replicates,
            'scope': 'market paths conditional on the fitted training seeds'
        })
    pd.DataFrame(output).to_csv(root / 'results' / 'paired_bootstrap.csv', index=False)
    return output
