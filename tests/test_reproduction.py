from pathlib import Path
import runpy
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
comparison = runpy.run_path(str(ROOT / 'scripts/numerical_comparison.py'))
arrays_close = comparison['arrays_close']
frames_close = comparison['frames_close']
metadata_close = comparison['metadata_close']


def test_subcent_pnl_drift_is_reported_as_numerically_close():
    tolerance = comparison['TOLERANCES']['pnl_dollars']
    assert arrays_close([100.0, -100.0], [100.005, -99.995], tolerance)
    assert not arrays_close([100.0], [100.02], tolerance)


def test_shape_and_nonfinite_mismatches_are_rejected():
    tolerance = comparison['TOLERANCES']['pnl_dollars']
    assert not arrays_close([1.0], [1.0, 1.0], tolerance)
    assert not arrays_close([np.inf], [np.inf], tolerance)
    assert not arrays_close([np.nan], [np.nan], tolerance)


def test_numeric_statistic_comparison_keeps_seed_identity_exact():
    a = pd.DataFrame({'seed': [0], 'method': ['Residual-Mixed'], 'variance': [55000.0]})
    b = pd.DataFrame({'seed': [0], 'method': ['Residual-Mixed'], 'variance': [55000.01]})
    assert frames_close(a, b)
    b.loc[0, 'seed'] = 1
    assert not frames_close(a, b)


def test_numerical_comparison_rejects_a_material_risk_change():
    a = pd.DataFrame({'variance_reduction_vs_delta_pct': [2.53]})
    b = pd.DataFrame({'variance_reduction_vs_delta_pct': [2.54]})
    assert not frames_close(a, b)


def test_checkpoint_selection_and_configuration_remain_exact():
    a = {'best_step': 300, 'config': {'cost': 0.001}, 'best_validation_variance': 34000.0}
    b = {'best_step': 300, 'config': {'cost': 0.001}, 'best_validation_variance': 34000.01}
    assert metadata_close(a, b)
    b['best_step'] = 320
    assert not metadata_close(a, b)
    b['best_step'] = 300
    b['config']['cost'] = 0.001000001
    assert not metadata_close(a, b)


def test_expected_missing_seed_standard_deviation_is_allowed():
    a = pd.DataFrame({'variance_seed_sd': [np.nan]})
    assert frames_close(a, a.copy())
    b = pd.DataFrame({'variance_seed_sd': [0.0]})
    assert not frames_close(a, b)
