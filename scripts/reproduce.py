"""Reproduce experiments in a new directory and compare with saved results.

Requires the dev dependencies and, unless --skip-report is set, pdflatex.
"""
from pathlib import Path
import argparse
import contextlib
import importlib.metadata as metadata
import json
import os
import platform
import runpy
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def record_environment():
    import torch
    packages = {}
    for name in [
        'numpy',
        'scipy',
        'pandas',
        'torch',
        'matplotlib',
        'pytest',
        'nbformat',
        'nbclient',
        'ipykernel',
        'PyMuPDF',
        'setuptools',
        'pip'
    ]:
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = 'not installed'
    return {
        'python': sys.version,
        'platform': platform.platform(),
        'machine': platform.machine(),
        'libc': platform.libc_ver(),
        'packages': packages,
        'torch_build': torch.__config__.show(),
        'device': 'cpu',
        'dtype': 'float32',
        'threads': 2,
        'deterministic_algorithms': True,
        'scope': 'No universal promise of bitwise identity across platforms or library versions.'
    }


def compare(reference, reproduced):
    import numpy as np
    import torch
    reference, reproduced = (Path(reference), Path(reproduced))
    checks = {'checkpoint_weights': {}, 'checkpoint_metadata': {}, 'results_files': {}}
    for p in sorted((reference / 'checkpoints').glob('*.pt')):
        old = torch.load(p, map_location='cpu', weights_only=True)
        new = torch.load(reproduced / 'checkpoints' / p.name, map_location='cpu', weights_only=True)
        checks['checkpoint_weights'][p.name] = old['state_dict'].keys() == new['state_dict'].keys() and all((
            torch.equal(v, new['state_dict'][k]) for k,
            v in old['state_dict'].items()
        ))
        ignore = {'state_dict', 'training_seconds'}
        checks['checkpoint_metadata'][p.name] = {
            k: v for k,
            v in old.items() if k not in ignore
        } == {k: v for k, v in new.items() if k not in ignore}
    names = [
        'metrics_by_seed.csv',
        'summary.csv',
        'paired_bootstrap.csv',
        'cost_sensitivity.csv',
        'band_selection.json',
        'executed_config.json',
        'experiment_manifest.json'
    ]
    names += [p.name for p in sorted((reference / 'results').glob('*_history.csv'))]
    for name in names:
        checks['results_files'][name] = (reference / 'results' / name).read_bytes() == (reproduced / 'results' / name).read_bytes()
    old = np.load(reference / 'results/test_pnl.npz')
    new = np.load(reproduced / 'results/test_pnl.npz')
    checks['pnl_arrays'] = {k: k in new.files and np.array_equal(old[k], new[k]) for k in old.files}
    checks['same_pnl_keys'] = set(old.files) == set(new.files)
    checks['maximum_absolute_pnl_difference'] = max((float(np.max(np.abs(old[k].astype(float) - new[k].astype(float)))) for k in old.files))
    checks['all_numerical_checks_passed'] = checks['same_pnl_keys'] and all((all(checks[k].values()) for k in [
        'checkpoint_weights',
        'checkpoint_metadata',
        'results_files',
        'pnl_arrays'
    ]))
    checks['ignored_fields'] = ['training_seconds', 'PDF creation metadata', 'checkpoint archive bytes']
    checks['explanation'] = 'Checkpoint tensors, deterministic metadata, histories, CSVs, and all per-path outcomes are compared. Runtime and archive/PDF metadata are not scientific results.'
    return checks


def execute_notebook(root):
    import nbformat
    from nbclient import NotebookClient
    from jupyter_client import KernelManager
    path = root / 'notebooks/Project_Demo.ipynb'
    notebook = nbformat.read(path, as_version=4)
    previous = os.environ.get('HEDGER_DEMO_ROOT')
    os.environ['HEDGER_DEMO_ROOT'] = str(root)
    try:
        km = KernelManager(kernel_name='python3')
        km.kernel_spec.argv = [sys.executable, '-m', 'ipykernel_launcher', '-f', '{connection_file}']
        client = NotebookClient(notebook, timeout=180, km=km, resources={'metadata': {'path': str(root)}})
        client.execute(cleanup_kc=True)
        nbformat.write(notebook, path)
    finally:
        if previous is None:
            os.environ.pop('HEDGER_DEMO_ROOT', None)
        else:
            os.environ['HEDGER_DEMO_ROOT'] = previous
    return {
        'executed_code_cells': sum((c.cell_type == 'code' for c in notebook.cells)),
        'errors': sum((o.output_type == 'error' for c in notebook.cells if c.cell_type == 'code' for o in c.outputs))
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('reproduction/full_run'))
    parser.add_argument('--mode', choices=['full', 'evaluate'], default='full')
    parser.add_argument(
        '--comparison',
        choices=['numerical', 'exact'],
        default='numerical',
        help='Explicit numerical tolerances (default) or strict bitwise comparison'
    )
    parser.add_argument(
        '--skip-report',
        action='store_true',
        help='Numerical audit only; no LaTeX required'
    )
    parser.add_argument('--skip-notebook', action='store_true')
    args = parser.parse_args(argv)
    target = args.out.resolve()
    if target.exists():
        parser.error(f'Output already exists; choose a new directory: {target}')
    if not args.skip_report and shutil.which('pdflatex') is None:
        parser.error('pdflatex is required for a full report build; install TeX Live or use --skip-report')
    target.mkdir(parents=True)
    (target / 'audit').mkdir()
    for folder in ['hedger', 'configs', 'notebooks', 'scripts']:
        shutil.copytree(ROOT / folder, target / folder, ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copytree(
        ROOT / 'paper',
        target / 'paper',
        ignore=shutil.ignore_patterns('*.aux', '*.log', '*.out', 'report.pdf', 'primary_table.tex', 'ablation_table.tex', 'numbers.tex', 'figures')
    )
    if args.mode == 'evaluate':
        shutil.copytree(ROOT / 'checkpoints', target / 'checkpoints')
        (target / 'results').mkdir()
        for p in (ROOT / 'results').glob('*_history.csv'):
            shutil.copy2(p, target / 'results' / p.name)
    env = record_environment()
    (target / 'audit/environment.json').write_text(json.dumps(env, indent=2) + '\n')
    test = subprocess.run([sys.executable, '-m', 'pytest', '-q'], cwd=ROOT, capture_output=True, text=True)
    (target / 'audit/tests.log').write_text(test.stdout + test.stderr)
    if test.returncode:
        raise RuntimeError('Tests failed; see ' + str(target / 'audit/tests.log'))
    print(test.stdout.strip(), flush=True)
    from hedger.config import Config
    from hedger.evaluation import run_experiments, paired_bootstrap
    config = Config.load(ROOT / 'configs/default.json')
    with (target / 'audit/experiment.log').open('w') as log:
        with contextlib.redirect_stdout(log):
            run_experiments(config, seeds=(0, 1, 2), root=target, reuse=args.mode == 'evaluate')
            paired_bootstrap(target)
            runpy.run_path(str(ROOT / 'scripts/sensitivity.py'))['run'](target)
    results = compare(ROOT, target)
    results['all_exact_numerical_checks_passed'] = results.pop('all_numerical_checks_passed')
    numerical = runpy.run_path(str(ROOT / 'scripts/numerical_comparison.py'))['compare_numerically'](ROOT, target)
    results['mode'] = args.mode
    results['comparison_mode'] = args.comparison
    results['numerical_tolerance_check'] = numerical
    results['required_comparison_passed'] = results['all_exact_numerical_checks_passed'] if args.comparison == 'exact' else numerical['all_numerical_tolerance_checks_passed']
    (target / 'audit/numerical_reproduction.json').write_text(json.dumps(results, indent=2) + '\n')
    print('Exact comparison:', results['all_exact_numerical_checks_passed'], flush=True)
    print('Numerical tolerance comparison:', numerical['all_numerical_tolerance_checks_passed'], flush=True)
    if not results['required_comparison_passed']:
        raise AssertionError('Reproduction comparison failed. Inspect audit/numerical_reproduction.json and environment.json. Reference files were not modified.')
    runpy.run_path(str(ROOT / 'scripts/make_figures.py'))['make_figures'](target)
    artifact_checks = {'figure_pngs': {}}
    for p in sorted((ROOT / 'paper/figures').glob('*.png')):
        artifact_checks['figure_pngs'][p.name] = p.read_bytes() == (target / 'paper/figures' / p.name).read_bytes()
    if not args.skip_report:
        runpy.run_path(str(ROOT / 'scripts/build_report.py'))['build'](target)
        runpy.run_path(str(ROOT / 'scripts/validate_report.py'))['validate'](target)
        import fitz
        artifact_checks['generated_latex'] = {name: (ROOT / 'paper' / name).read_bytes() == (target / 'paper' / name).read_bytes() for name in [
            'numbers.tex',
            'primary_table.tex',
            'ablation_table.tex'
        ]}
        with fitz.open(ROOT / 'paper/report.pdf') as reference_pdf, fitz.open(target / 'paper/report.pdf') as new_pdf:
            artifact_checks['pdf_text_exact'] = [p.get_text() for p in reference_pdf] == [p.get_text() for p in new_pdf]
    if not args.skip_notebook:
        outcome = execute_notebook(target)
        (target / 'audit/notebook_execution.json').write_text(json.dumps(outcome, indent=2) + '\n')
    artifact_checks['all_checked_artifacts_exact'] = all(artifact_checks['figure_pngs'].values()) and all(artifact_checks.get('generated_latex', {}).values()) and artifact_checks.get('pdf_text_exact', True)
    (target / 'audit/artifact_reproduction.json').write_text(json.dumps(artifact_checks, indent=2) + '\n')
    from PIL import Image
    artifact_checks['figure_sizes_match'] = {}
    for p in sorted((ROOT / 'paper/figures').glob('*.png')):
        with Image.open(p) as original, Image.open(target / 'paper/figures' / p.name) as reproduced:
            artifact_checks['figure_sizes_match'][p.name] = original.size == reproduced.size
    artifact_checks['comparison_mode'] = args.comparison
    artifact_checks['all_required_checks_passed'] = artifact_checks['all_checked_artifacts_exact'] if args.comparison == 'exact' else all(artifact_checks['figure_sizes_match'].values())
    artifact_checks['scope'] = 'Exact plot/table/PDF-text comparisons are recorded in both modes. Numerical mode allows rendering and last-decimal differences after numeric checks, report validation, and notebook execution pass.'
    (target / 'audit/artifact_reproduction.json').write_text(json.dumps(artifact_checks, indent=2) + '\n')
    if not artifact_checks['all_required_checks_passed']:
        raise AssertionError('Plot/report artifact mismatch; see audit/artifact_reproduction.json.')
    print('Reproduction completed:', target, flush=True)
    print('Delivered reference results were not overwritten.', flush=True)
if __name__ == '__main__':
    main()
