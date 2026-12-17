"""Numerical reproduction checks with explicit tolerances and exact metadata checks."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
TOLERANCES = {
    'weights': {'rtol': 1e-05, 'atol': 1e-05},
    'pnl_dollars': {'rtol': 0.0, 'atol': 0.01},
    'statistics': {'rtol': 1e-05, 'atol': 0.0001},
    'variance_seed_sd': {'rtol': 1e-05, 'atol': 0.02},
    'percentage_points': {'rtol': 1e-05, 'atol': 0.002}
}
EXACT_COLUMNS = {'seed', 'test_seed', 'paths', 'n_seeds', 'replicates', 'update', 'cost_bps'}


def arrays_close(reference, candidate, tolerance, allow_nan=False):
    a, b = (np.asarray(reference), np.asarray(candidate))
    if a.shape != b.shape or np.isinf(a).any() or np.isinf(b).any():
        return False
    if not allow_nan and (np.isnan(a).any() or np.isnan(b).any()):
        return False
    return bool(np.allclose(a, b, equal_nan=allow_nan, **tolerance))


def frames_close(reference, candidate):
    if list(reference.columns) != list(candidate.columns) or reference.shape != candidate.shape:
        return False
    for column in reference.columns:
        a, b = (reference[column], candidate[column])
        if column in EXACT_COLUMNS or not pd.api.types.is_numeric_dtype(a):
            if not a.equals(b):
                return False
            continue
        category = 'statistics'
        if column == 'variance_seed_sd':
            category = 'variance_seed_sd'
        elif column in {
            'variance_reduction_vs_delta_pct',
            'variance_reduction_pct',
            'vr_pct',
            'ci_low',
            'ci_high'
        }:
            category = 'percentage_points'
        if not arrays_close(a, b, TOLERANCES[category], allow_nan=True):
            return False
    return True


def metadata_close(reference, candidate, key=''):
    if isinstance(reference, dict):
        return isinstance(candidate, dict) and reference.keys() == candidate.keys() and all((
            metadata_close(v, candidate[k], k) for k,
            v in reference.items()
        ))
    if isinstance(reference, list):
        return isinstance(candidate, list) and len(reference) == len(candidate) and all((
            metadata_close(a, b, key) for a,
            b in zip(reference, candidate)
        ))
    if key in {'validation_variance', 'best_validation_variance'}:
        return arrays_close(reference, candidate, TOLERANCES['statistics'])
    return reference == candidate


def compare_numerically(reference, candidate):
    reference, candidate = (Path(reference), Path(candidate))
    checks = {'checkpoint_weights': {}, 'checkpoint_metadata': {}, 'result_files': {}}
    checks['same_checkpoint_files'] = {p.name for p in (reference / 'checkpoints').glob('*.pt')} == {p.name for p in (candidate / 'checkpoints').glob('*.pt')}
    weights_max = 0.0
    for path in sorted((reference / 'checkpoints').glob('*.pt')):
        a = torch.load(path, map_location='cpu', weights_only=True)
        b = torch.load(candidate / 'checkpoints' / path.name, map_location='cpu', weights_only=True)
        same_keys = a['state_dict'].keys() == b['state_dict'].keys()
        checks['checkpoint_weights'][path.name] = same_keys and all((
            arrays_close(v.numpy(), b['state_dict'][k].numpy(), TOLERANCES['weights']) for k,
            v in a['state_dict'].items()
        ))
        if same_keys:
            weights_max = max(
                weights_max,
                *(float((v - b['state_dict'][k]).abs().max()) for k, v in a['state_dict'].items())
            )
        excluded = {'state_dict', 'training_seconds'}
        checks['checkpoint_metadata'][path.name] = metadata_close(
            {k: v for k, v in a.items() if k not in excluded},
            {k: v for k, v in b.items() if k not in excluded}
        )
    csv_names = ['metrics_by_seed.csv', 'summary.csv', 'paired_bootstrap.csv', 'cost_sensitivity.csv']
    csv_names += [p.name for p in sorted((reference / 'results').glob('*_history.csv'))]
    for name in csv_names:
        checks['result_files'][name] = frames_close(
            pd.read_csv(reference / 'results' / name),
            pd.read_csv(candidate / 'results' / name)
        )
    for name in ['band_selection.json', 'executed_config.json', 'experiment_manifest.json']:
        checks['result_files'][name] = metadata_close(
            json.loads((reference / 'results' / name).read_text()),
            json.loads((candidate / 'results' / name).read_text())
        )
    with np.load(reference / 'results/test_pnl.npz') as a, np.load(candidate / 'results/test_pnl.npz') as b:
        checks['same_pnl_keys'] = set(a.files) == set(b.files)
        checks['pnl_arrays'] = {k: k in b.files and arrays_close(
            a[k],
            b[k],
            TOLERANCES['pnl_dollars']
        ) for k in a.files}
        checks['maximum_absolute_pnl_difference_dollars'] = max((float(np.max(np.abs(a[k].astype(float) - b[k].astype(float)))) for k in a.files if k in b.files))
    checks['maximum_absolute_weight_difference'] = weights_max
    checks['tolerances'] = TOLERANCES
    checks['all_numerical_tolerance_checks_passed'] = checks['same_pnl_keys'] and checks['same_checkpoint_files'] and all((all(checks[k].values()) for k in [
        'checkpoint_weights',
        'checkpoint_metadata',
        'result_files',
        'pnl_arrays'
    ]))
    return checks
