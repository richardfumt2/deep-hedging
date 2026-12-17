from dataclasses import replace
import math
import numpy as np
import pandas as pd
import pytest
import torch
from hedger.config import Config
from hedger.market import Paths, simulate
from hedger.pricing import put_price_delta, numpy_put_price_delta
from hedger.policy import Actor
from hedger.environment import rollout, variance_objective
from hedger.evaluation import metrics, run_experiments, paired_bootstrap
from hedger.training import load_actor, seed_everything


def as_double(paths):
    return Paths(
        paths.spot.double(),
        paths.volatility.double(),
        paths.initial_put.double(),
        paths.tau.double(),
        paths.terminal_put.double(),
        paths.label
    )

@pytest.mark.parametrize(
    'setting',
    [dict(spot=0), dict(cost=float('nan')), dict(batch_size=1), dict(rate=float('inf')), dict(steps=2.5), dict(updates=-1), dict(threads=0), dict(dividend=0.01)]
)
def test_reject_invalid_configuration(setting):
    with pytest.raises(ValueError):
        Config(**setting)

@pytest.mark.parametrize('regime', ['gbm', 'high_vol', 'jump', 'ood_jump'])
def test_zero_residual_is_exact_delta(regime):
    c = Config()
    paths = simulate(c, 32, 101, regime)
    actual = rollout(Actor(c), c, paths, save_actions=True)
    expected = rollout('delta', c, paths, save_actions=True)
    assert torch.equal(actual.actions, expected.actions)
    assert torch.equal(actual.pnl, expected.pnl)

@pytest.mark.parametrize('q', [1, -1])
def test_ledger_matches_independent_discounted_gain_identity(q):
    c = replace(Config(), rate=0.07, option_position=q)
    p = as_double(simulate(c, 64, 852, 'jump'))
    out = rollout('delta', c, p, save_actions=True)
    h = out.actions
    discounts = torch.exp(-c.rate * torch.arange(c.steps + 1, dtype=torch.float64) * c.dt)
    discounted_spot = p.spot * discounts
    gains = (h * torch.diff(discounted_spot, dim=1)).sum(dim=1)
    option = q * (discounts[-1] * p.terminal_put - p.initial_put)
    expected = c.multiplier * (option + gains) - out.costs
    assert torch.allclose(out.pnl, expected, atol=1e-09, rtol=1e-10)


def test_torch_prices_agree_with_independent_scipy_and_parity():
    s = np.array([80.0, 100.0, 120.0])
    tau = 0.3
    vol = 0.55
    r = 0.02
    p, d = put_price_delta(torch.tensor(s), 100.0, tau, vol, r)
    pp, dd = numpy_put_price_delta(s, 100.0, tau, vol, r)
    assert np.allclose(p.numpy(), pp, atol=1e-11)
    assert np.allclose(d.numpy(), dd, atol=1e-12)
    from scipy.stats import norm
    d1 = (np.log(s / 100) + (r + 0.5 * vol ** 2) * tau) / (vol * np.sqrt(tau))
    call = s * norm.cdf(d1) - 100 * np.exp(-r * tau) * norm.cdf(d1 - vol * np.sqrt(tau))
    assert np.allclose(call - pp, s - 100 * np.exp(-r * tau), atol=1e-11)


def test_pathwise_gradient_matches_finite_difference():
    seed_everything(17)
    c = replace(Config(), steps=6)
    p = as_double(simulate(c, 48, 919, 'jump'))
    model = Actor(c).double()
    with torch.no_grad():
        model.net[-1].weight.uniform_(-0.03, 0.03)
        model.net[-1].bias.fill_(0.06)

    def loss():
        return variance_objective(rollout(model, c, p).pnl, c.spot * c.multiplier)
    loss().backward()
    weight = model.net[-1].bias
    analytic = weight.grad[0].item()
    initial = weight[0].item()
    eps = 1e-05
    with torch.no_grad():
        weight[0] = initial + eps
        plus = loss().item()
        weight[0] = initial - eps
        minus = loss().item()
        weight[0] = initial
    numerical = (plus - minus) / (2 * eps)
    assert abs(analytic - numerical) < max(1e-09, abs(numerical) * 0.0001)

@pytest.mark.parametrize('regime', ['gbm', 'high_vol', 'jump', 'ood_jump'])
def test_compensated_stock_mean_within_monte_carlo_error(regime):
    torch.set_num_threads(2)
    c = replace(Config(), steps=1, rate=0.03)
    p = simulate(c, 100000, 3001, regime)
    returns = (p.spot[:, -1] / c.spot).double()
    standard_error = returns.std(unbiased=True).item() / math.sqrt(p.n)
    assert abs(returns.mean().item() - math.exp(c.rate * c.dt)) < 5 * standard_error


def test_integer_spot_configuration_keeps_floating_paths():
    c = replace(Config(), spot=100, strike=100)
    p = simulate(c, 10, 33)
    assert p.spot.is_floating_point()
    assert torch.all(p.volatility > 0)


def test_cash_premium_shift_for_fixed_delta_is_only_deterministic_shift():
    c = replace(Config(), rate=0.04)
    p = simulate(c, 64, 89, 'jump')
    shifted = Paths(p.spot, p.volatility, p.initial_put + 2, p.tau, p.terminal_put, p.label)
    a = rollout('delta', c, p).pnl
    b = rollout('delta', c, shifted).pnl
    assert torch.allclose(b - a, torch.full_like(a, -200), atol=0.003)


def test_bootstrap_and_metrics_definitions():
    x = np.arange(-100.0, 100.0)
    result = metrics(x, np.ones_like(x), 2 * np.ones_like(x))
    assert result['variance'] == np.var(x, ddof=1)
    assert result['es95_loss'] == 95.5
    assert result['mean_cost'] == 1


def test_seed_blocks_cannot_overlap_test_or_validation(tmp_path):
    with pytest.raises(ValueError, match='overlap'):
        run_experiments(Config(), seeds=[60], root=tmp_path)
    with pytest.raises(ValueError, match='distinct'):
        run_experiments(Config(), seeds=[0, 0], root=tmp_path)

@pytest.mark.parametrize('scale', [0, -1, float('nan')])
def test_invalid_variance_scale_rejected(scale):
    with pytest.raises(ValueError):
        variance_objective(torch.tensor([1.0, 2.0]), scale)


def test_small_complete_experiment_reproduces_from_fresh_training(tmp_path):
    c = replace(
        Config(),
        steps=3,
        updates=2,
        batch_size=16,
        validation_paths=32,
        test_paths=32,
        eval_every=1
    )
    roots = [tmp_path / 'first', tmp_path / 'second']
    for root in roots:
        run_experiments(c, seeds=[0], root=root)
        paired_bootstrap(root, replicates=20)
    a = np.load(roots[0] / 'results/test_pnl.npz')
    b = np.load(roots[1] / 'results/test_pnl.npz')
    assert len(a.files) == 36
    assert set(a.files) == set(b.files)
    assert all((np.array_equal(a[k], b[k]) for k in a.files))
    for filename in ['metrics_by_seed.csv', 'summary.csv', 'paired_bootstrap.csv']:
        assert (roots[0] / 'results' / filename).read_bytes() == (roots[1] / 'results' / filename).read_bytes()
    model, loaded, _ = load_actor(roots[0] / 'checkpoints/residual_mixed_seed0.pt')
    assert loaded == c
