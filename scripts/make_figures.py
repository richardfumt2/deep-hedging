"""Build figures from saved experiment outputs."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def make_figures(root=Path('.')):
    root = Path(root)
    output = root / 'paper' / 'figures'
    output.mkdir(parents=True, exist_ok=True)

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(output / (name + '.png'), dpi=220, bbox_inches='tight')
        fig.savefig(output / (name + '.pdf'), bbox_inches='tight')
        plt.close(fig)
    history = []
    fig, ax = plt.subplots(figsize=(3.4, 2.25))
    for name, tag in [
        ('Residual actor', 'residual_mixed'),
        ('Direct actor', 'direct_mixed'),
        ('Frozen volatility', 'frozen_vol_mixed')
    ]:
        files = list((root / 'results').glob(tag + '_seed*_history.csv'))
        data = pd.concat([pd.read_csv(p) for p in files])
        g = data.groupby('update').validation_variance
        mean = g.mean()
        sd = g.std()
        ax.plot(mean.index, mean.values / 1000, label=name)
        ax.fill_between(mean.index, (mean - sd) / 1000, (mean + sd) / 1000, alpha=0.15)
    ax.set_xlabel('Policy-gradient update', fontsize=9)
    ax.set_ylabel('Variance (thousand dollars²)', fontsize=9)
    ax.legend(fontsize=7)
    ax.grid(alpha=0.2)
    save(fig, 'training')
    data = pd.read_csv(root / 'results' / 'paired_bootstrap.csv')
    fig, ax = plt.subplots(figsize=(3.4, 2.25))
    x = np.arange(len(data))
    ax.errorbar(
        x,
        data.vr_pct,
        yerr=np.vstack((data.vr_pct - data.ci_low, data.ci_high - data.vr_pct)),
        fmt='o',
        capsize=4
    )
    ax.axhline(0, linestyle='--', linewidth=1)
    ax.set_xticks(x, ['GBM', 'High vol.', 'Jump', 'Severe\njump'])
    ax.set_ylabel('Variance reduction (%)', fontsize=9)
    ax.grid(axis='y', alpha=0.2)
    save(fig, 'variance_reduction')
    pnl = np.load(root / 'results' / 'test_pnl.npz')
    fig, ax = plt.subplots(figsize=(3.4, 2.25))
    baseline = pnl['jump__Delta__-1']
    agent = np.concatenate([pnl[k] for k in pnl.files if k.startswith('jump__Residual-Mixed__')])
    bins = np.linspace(min(baseline.min(), agent.min()), max(baseline.max(), agent.max()), 100)
    ax.hist(baseline, bins=bins, density=True, histtype='step', label='Daily delta')
    ax.hist(agent, bins=bins, density=True, histtype='step', label='Residual actor (3-seed mixture)')
    ax.set_xlabel('Terminal P&L per contract ($)', fontsize=9)
    ax.set_ylabel('Density', fontsize=9)
    ax.legend(fontsize=7)
    ax.grid(alpha=0.2)
    save(fig, 'pnl_distribution')
    sensitivity = pd.read_csv(root / 'results' / 'cost_sensitivity.csv')
    group = sensitivity.groupby('cost_bps').variance_reduction_pct
    fig, ax = plt.subplots(figsize=(3.4, 2.25))
    ax.errorbar(group.mean().index, group.mean().values, yerr=group.std().values, fmt='o-', capsize=4)
    ax.axhline(0, linestyle='--', linewidth=1)
    ax.set_xlabel('Transaction-cost rate (basis points)', fontsize=9)
    ax.set_ylabel('Variance reduction (%)', fontsize=9)
    ax.grid(alpha=0.2)
    save(fig, 'cost_sensitivity')
    return output
if __name__ == '__main__':
    make_figures()
