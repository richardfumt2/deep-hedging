# Deep Hedging

**Dianhong Fu (df2919)** · ELEN E6885 Reinforcement Learning · Columbia University

Code for **Risk-Aware Reinforcement Learning for Dynamic Put Option Hedging under Stochastic Market Regimes**.

This project studies whether a neural policy can reduce the terminal P&L variance of a long put and its stock hedge after transaction costs. All data are simulated; no market-data service, API key, or historical dataset is needed.

[Paper](paper/report.pdf) · [Methodology](docs/METHODOLOGY.md) · [Reproduction details](docs/REPRODUCIBILITY.md)

## Study

| Component | Setup |
|---|---|
| Environment | Calm geometric Brownian motion, high-volatility diffusion, and compensated jump processes. The regime is fixed within each episode. |
| Agent | A neural policy adjusts the stock position against one long European-style put. The main policy learns a bounded residual around the Black–Scholes delta hedge. |
| Objective | Minimize terminal net P&L variance, including stock opening, rebalancing, and liquidation costs. |
| Baselines | Daily Black–Scholes delta, static initial delta, and a validation-selected no-trade band; no hedge and fixed-volatility delta are additional references. |
| Experiments | Four neural designs, three training seeds each, and 10,000 shared test paths per scenario. Severe jumps are held out from training and validation. |

The policy is trained with pathwise episodic policy gradients through a differentiable portfolio ledger. It is not PPO, DQN, price prediction, or supervised delta regression. Each episode starts at stock price and strike 100, runs for 20 daily intervals, and uses a 100-share contract multiplier. The default trading cost is 10 basis points of traded stock notional. The exact simulation equations and seed protocol are in [the methodology](docs/METHODOLOGY.md).

## Results

Variance reduction relative to daily delta, averaged over the three main-policy training seeds:

| Test scenario | Variance reduction | Conditional 95% bootstrap interval |
|---|---:|---:|
| Calm GBM | −5.95% | [−6.65%, −5.17%] |
| High volatility | +0.15% | [+0.01%, +0.31%] |
| Jump stress | +2.53% | [+2.24%, +2.83%] |
| Severe jumps (held out) | +0.36% | [+0.06%, +0.65%] |

Negative reduction means worse performance. The improvement under jump stress is modest, and expected-shortfall loss is slightly worse. These intervals measure test-path uncertainty conditional on the fitted models, not uncertainty over all possible training runs. The selected no-trade threshold is zero, so that baseline matches daily delta in this experiment.

The initial put mark is Black–Scholes even in jump regimes; it is a modeling convention, not a fair jump-model price. These results do not demonstrate real-market profitability or a globally optimal policy. Full outputs are in [`results/`](results/).

## Setup

Run commands from the repository root. Python 3.13 is recommended because the recorded experiments used Python 3.13.5 on Linux with CPU PyTorch 2.10.0.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1` instead.

For the exact dependency versions recorded in the reference run, use `requirements-tested.txt` before installing the local package with `--no-deps --no-build-isolation`. Those pins describe the tested Linux CPU environment, not a portable lockfile. A fresh network installation was not verified in this environment.

The import package remains `hedger` and the command remains `option-hedger` so the existing experiment commands continue to work.

## Test

```bash
python scripts/verify_manifest.py
python -m pytest -q
```

The tests cover pricing, hedge signs, self-financing accounting, costs, gradients, causal observations, random seeds, and a small end-to-end training run. GitHub Actions is configured to install the package and run the tests on pushes and pull requests; a hosted run still needs to execute after the repository is uploaded.

## Reproduce

The reproduction script writes to a **new** directory and leaves the reference results unchanged.

Evaluate the supplied checkpoints without retraining:

```bash
python scripts/reproduce.py --mode evaluate --out reproduction/evaluation --skip-report
```

Retrain all 12 policies and reproduce the numerical experiment:

```bash
python scripts/reproduce.py --mode full --out reproduction/full_run --skip-report
```

Both commands also run tests, regenerate figures, and execute the notebook. Remove `--skip-report` to rebuild and validate the PDF; this requires `pdflatex` and the packages described in [the reproduction guide](docs/REPRODUCIBILITY.md). The approved PDF is already included at `paper/report.pdf`.

Numerical tolerances and exact equality are reported separately. Earlier full retraining passed the numerical checks but was not bit-for-bit identical to the saved reference. The allowed per-path P&L difference is at most $0.01 per contract; the remaining rules are in [`scripts/numerical_comparison.py`](scripts/numerical_comparison.py). Add `--comparison exact` to require strict equality, which can fail across runs or environments. No tolerance was relaxed for this GitHub packaging step.

For a separate custom experiment:

```bash
option-hedger run --config configs/default.json --seeds 0 1 2 --out reproduction/custom
```

The CLI can overwrite files in its output directory, so use a fresh path. `notebooks/Project_Demo.ipynb` reviews the saved results and evaluates one checkpoint.

## Repository layout

```text
hedger/        Simulator, pricing, policy, portfolio ledger, training, evaluation
configs/       Experiment configuration
checkpoints/   12 validation-selected policies
results/       Metrics, histories, bootstrap intervals, and terminal P&L arrays
scripts/       Reproduction, sensitivity, plotting, and report tools
tests/         Numerical, accounting, training, and repository checks
notebooks/     Executed project demonstration
paper/         Approved PDF, LaTeX sources, and figures
docs/          Methodology, research overview, citations, and reproduction guide
audit/         Current packaging checks and earlier reproduction evidence
```

The paper, simulation parameters, checkpoints, and recorded results are unchanged from the approved v1.3 project. Code cleanup removes redundant prose and changes formatting, not the model or its objective. The checksum manifest verifies the delivered files. After intentional edits, regenerate it with `python scripts/verify_manifest.py --write`.

## Acknowledgment

The code, executed simulation experiments, analysis, verification scripts, and manuscript were revised with AI assistance.
