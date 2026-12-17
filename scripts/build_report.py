"""Generate numerical tables/macros and compile the ICML-format course PDF."""
from pathlib import Path
import argparse, os, subprocess, sys
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]


def generate_tables(root=ROOT):
    global ROOT
    ROOT = Path(root).resolve()
    s = pd.read_csv(ROOT / 'results' / 'summary.csv')

    def row(regime, method):
        return s[(s.regime == regime) & (s.method == method)].iloc[0]
    boot = pd.read_csv(ROOT / 'results' / 'paired_bootstrap.csv').set_index('regime')
    a = row('jump', 'Residual-Mixed')
    d = row('jump', 'Delta')
    commands = {
        'JumpReduction': f'{a.variance_reduction_vs_delta_pct:.2f}\\%',
        'CalmIncrease': f"{-row('gbm', 'Residual-Mixed').variance_reduction_vs_delta_pct:.2f}\\%",
        'JumpDeltaVariance': f'{d.variance_mean:,.2f}',
        'JumpAgentVariance': f'{a.variance_mean:,.2f}',
        'JumpDeltaSD': f'{d.sd:.2f}',
        'JumpAgentSD': f'{a.sd:.2f}',
        'JumpAgentCost': f'{a.mean_cost:.2f}',
        'JumpDeltaCost': f'{d.mean_cost:.2f}',
        'JumpAgentMean': f'{a.mean_pnl:.2f}',
        'JumpDeltaMean': f'{d.mean_pnl:.2f}',
        'JumpAgentES': f'{a.es95_loss:.2f}',
        'JumpDeltaES': f'{d.es95_loss:.2f}'
    }
    for reg, prefix in [('gbm', 'Calm'), ('high_vol', 'High'), ('jump', 'Jump'), ('ood_jump', 'Severe')]:
        b = boot.loc[reg]
        commands[prefix + 'CI'] = f'[{b.ci_low:.2f}\\%, {b.ci_high:.2f}\\%]'
        commands[prefix + 'Reduction'] = f'{b.vr_pct:.2f}\\%'
    (ROOT / 'paper' / 'numbers.tex').write_text(''.join((
        '\\newcommand{\\' + k + '}{' + v + '}\n' for k,
        v in commands.items()
    )))
    names = {'gbm': 'Calm GBM', 'high_vol': 'High vol.', 'jump': 'Jump', 'ood_jump': 'Severe jump'}
    lines = [
        '\\begin{table}[t]\\centering\\small',
        '\\caption{Terminal P\\&L variance, in thousands of dollars squared. Agent entries are mean $\\pm$ seed SD; reductions compare mean variances.}',
        '\\label{tab:primary}',
        '\\setlength{\\tabcolsep}{3pt}',
        '\\begin{tabular}{lrrr}\\toprule',
        'Regime & Delta & Residual & Reduction\\\\\\midrule'
    ]
    for reg, name in names.items():
        a = row(reg, 'Residual-Mixed')
        d = row(reg, 'Delta')
        lines.append(f'{name} & {d.variance_mean / 1000:.2f} & ${a.variance_mean / 1000:.2f}\\pm {a.variance_seed_sd / 1000:.2f}$ & ${a.variance_reduction_vs_delta_pct:+.2f}\\%$\\\\')
    lines += ['\\bottomrule\\end{tabular}', '\\end{table}']
    (ROOT / 'paper' / 'primary_table.tex').write_text('\n'.join(lines) + '\n')
    lines = [
        '\\begin{table}[t]\\centering\\small',
        '\\caption{Jump-scenario comparisons. Variance is in thousands of dollars squared; mean P\\&L and 95\\% expected-shortfall loss are dollars. Learned metrics average three seeds.}',
        '\\label{tab:ablation}',
        '\\setlength{\\tabcolsep}{3pt}',
        '\\begin{tabular}{lrrr}\\toprule',
        'Method & Variance & Mean & ES loss\\\\\\midrule'
    ]
    for method, name in [
        ('Unhedged', 'No hedge'),
        ('Static', 'Static delta'),
        ('Delta', 'Daily delta'),
        ('FixedVol-Delta', 'Initial-vol. delta'),
        ('Band-Delta', 'Selected band'),
        ('Residual-Mixed', 'Residual, mixed'),
        ('Direct-Mixed', 'Direct, mixed'),
        ('FrozenVol-Mixed', 'Frozen-vol. actor'),
        ('Residual-GBM', 'Residual, GBM')
    ]:
        a = row('jump', method)
        lines.append(f'{name} & {a.variance_mean / 1000:.2f} & {a.mean_pnl:.2f} & {a.es95_loss:.2f}\\\\')
    lines += ['\\bottomrule\\end{tabular}', '\\end{table}']
    (ROOT / 'paper' / 'ablation_table.tex').write_text('\n'.join(lines) + '\n')


def build(root=ROOT):
    generate_tables(root)
    for _ in range(2):
        result = subprocess.run(
            ['pdflatex', '-interaction=nonstopmode', '-halt-on-error', 'report.tex'],
            cwd=ROOT / 'paper',
            capture_output=True,
            text=True,
            env={**os.environ, 'SOURCE_DATE_EPOCH': '1797422400', 'FORCE_SOURCE_DATE': '1'}
        )
        if result.returncode:
            raise RuntimeError(result.stdout[-7000:])
    print('Built', ROOT / 'paper' / 'report.pdf')
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    args = parser.parse_args()
    build(args.root)
