# Reproducing Deep Hedging

## Environment

The reference experiment used Python 3.13.5, CPU PyTorch 2.10.0+cpu, NumPy 2.3.5, SciPy 1.17.0, pandas 2.2.3, and float32 tensors on Linux x86-64. Training sets two CPU threads and enables PyTorch deterministic algorithms. The full record is `audit/reference/environment.json`; the exact installed dependency closure is `requirements-tested.txt`.

The simplest installation is:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

The recorded-version alternative is:

```bash
python -m pip install -r requirements-tested.txt
python -m pip install --no-deps --no-build-isolation -e .
```

The pinned file targets the original Linux CPU environment. It was not tested through a fresh network installation, and it should not be treated as a cross-platform lockfile. The GitHub workflow is a test workflow, not a claim that hosted runners exactly reproduce the reference hardware.

## Reference files

`configs/default.json` is the experiment configuration. `checkpoints/` contains the twelve validation-selected policies. `results/` contains all training histories, metrics, bootstrap intervals, cost sensitivity, and 68 arrays of per-path terminal P&L. `paper/report.pdf` is the unchanged approved report.

The current repository packaging checks are under `audit/`. Files under `audit/reference/` are evidence from the earlier v1.3 full reproduction, not newly executed GitHub Actions logs. They retain both the failed strict comparison and the successful numerical comparison.

`audit/reference_artifacts.json` records SHA-256 digests of the preserved scientific artifacts. `audit/source_equivalence.json` records executable syntax-tree digests before and after comment and formatting cleanup. These compare actual files, not just recorded pass flags.

## Commands

Run from the repository root. Each reproduction output path must be new.

```bash
python scripts/verify_manifest.py
python -m pytest -q
python scripts/reproduce.py --mode evaluate --out reproduction/evaluation --skip-report
python scripts/reproduce.py --mode full --out reproduction/full_run --skip-report
```

Evaluation mode loads supplied checkpoints; full mode trains all designs from scratch. Both modes compare against the saved reference, regenerate figures, and execute the demonstration notebook. Notebook execution uses the current Python interpreter. `--skip-notebook` omits that step explicitly.

The default numerical comparison checks model weights, selected training updates, metadata, histories, tables, and every terminal P&L array. It separately records exact equality. A failure stops the workflow rather than replacing the reference outputs.

## Tolerances

| Quantity | Absolute tolerance | Relative tolerance |
|---|---:|---:|
| Model weights | 1e-5 | 1e-5 |
| Terminal P&L, dollars per contract | 0.01 | 0 |
| General statistics | 1e-4 | 1e-5 |
| Across-seed standard deviation of variance | 0.02 | 1e-5 |
| Variance-reduction percentages and interval endpoints, percentage points | 0.002 | 1e-5 |

Seeds, configuration, selected training updates, labels, and other discrete metadata must agree exactly. The implementation is `scripts/numerical_comparison.py`.

Earlier fresh retraining had a maximum per-path P&L difference of $0.005432 per contract. It passed these tolerances but not strict equality. The cause of that last-bit drift was not isolated. Do not describe the study as universally bitwise reproducible. Use `--comparison exact` to demand strict comparison and inspect the result rather than assuming it will pass.

## Report build

Omit `--skip-report` for a complete reproduction including PDF build and validation. The supplied PDF can be read without LaTeX. On Debian/Ubuntu, the usual TeX Live prerequisites are:

```bash
sudo apt-get install texlive-latex-base texlive-latex-recommended \
  texlive-latex-extra texlive-science texlive-fonts-recommended
```

The style-file provenance and its limitations are documented in `paper/STYLE_PROVENANCE.md`. This GitHub packaging revision does not change the paper, bibliography, style, or figures.

## Changing the project

The SHA-256 manifest is a release-integrity check. Intentional edits require updating it with:

```bash
python scripts/verify_manifest.py --write
```

`tests/test_repository.py` also checks the preserved v1.3 artifact and source digests. When intentionally changing the scientific implementation, update or replace these preservation tests as part of the change; do not label new experiments as the same reference run. The ordinary unit tests should continue to cover pricing, accounting, gradients, and causality.

Generated reproduction directories, virtual environments, secrets, caches, and build products are ignored by Git. The saved reference `results/` and `checkpoints/` are deliberately tracked.
