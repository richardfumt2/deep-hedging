from dataclasses import replace
import math
import numpy as np
import pytest
import torch
from hedger.config import Config
from hedger.market import Paths, simulate
from hedger.pricing import put_price_delta
from hedger.policy import Actor
from hedger.environment import rollout, variance_objective


def test_put_delta_sign_and_maturity():
    p, d = put_price_delta(torch.tensor([90.0, 100.0, 110.0]), 100.0, 0.1, 0.5)
    assert torch.all((d >= -1) & (d <= 0))
    assert p[0] > p[-1]
    p, d = put_price_delta(torch.tensor([90.0, 110.0]), 100.0, 0.0, 0.5)
    assert torch.allclose(p, torch.tensor([10.0, 0.0]))
    assert torch.allclose(d, torch.tensor([-1.0, 0.0]))


def test_delta_matches_price_finite_difference():
    s = torch.tensor([90.0, 100.0, 110.0], dtype=torch.float64)
    p, d = put_price_delta(s, 100.0, 0.25, 0.4, 0.03)
    ph, _ = put_price_delta(s + 0.0001, 100.0, 0.25, 0.4, 0.03)
    pl, _ = put_price_delta(s - 0.0001, 100.0, 0.25, 0.4, 0.03)
    assert torch.allclose((ph - pl) / 0.0002, d, atol=1e-06)


def test_unhedged_matches_payoff_minus_premium():
    c = Config()
    p = simulate(c, 100, 2, 'jump')
    o = rollout('unhedged', c, p)
    assert torch.allclose(o.pnl, c.multiplier * (p.terminal_put - p.initial_put), atol=0.0001)
    assert o.costs.sum() == 0


def test_round_trip_costs_positive_and_correct():
    c = replace(Config(), steps=2)
    p = Paths(
        torch.full((2, 3), 100.0),
        torch.full((2, 3), 0.5),
        torch.zeros(2),
        torch.tensor([[0.1, 0.05, 0.0], [0.1, 0.05, 0.0]]),
        torch.zeros(2),
        'constant'
    )
    o = rollout('static', c, p, save_actions=True)
    h = o.actions[:, 0]
    expected = 2 * c.cost * 100 * h.abs() * c.multiplier
    assert torch.allclose(o.costs, expected, atol=0.0001)
    assert torch.allclose(o.pnl, -expected, atol=0.002)
    assert torch.all(o.costs > 0)


def test_multiplier_applied_once():
    c = Config()
    paths = simulate(c, 50, 7)
    a = rollout('delta', c, paths)
    b = rollout('delta', replace(c, multiplier=1), paths)
    assert torch.allclose(a.pnl, 100 * b.pnl, atol=0.0001)
    assert torch.allclose(a.costs, 100 * b.costs, atol=0.0001)


def test_long_and_short_hedge_direction():
    c = Config()
    p = simulate(c, 10, 0)
    a = rollout('delta', c, p, save_actions=True)
    b = rollout('delta', replace(c, option_position=-1), p, save_actions=True)
    assert torch.all((a.actions >= 0) & (a.actions <= 1))
    assert torch.all((b.actions <= 0) & (b.actions >= -1))
    assert torch.allclose(a.actions, -b.actions)


def test_reproducible_paths():
    c = Config()
    assert torch.equal(simulate(c, 100, 123).spot, simulate(c, 100, 123).spot)
    assert not torch.equal(simulate(c, 100, 123).spot, simulate(c, 100, 124).spot)


def test_financing_zero_trade():
    c = replace(Config(), rate=0.04)
    p = simulate(c, 32, 23)
    o = rollout('unhedged', c, p)
    expected = c.multiplier * (p.terminal_put * math.exp(-c.rate * c.steps * c.dt) - p.initial_put)
    assert torch.allclose(o.pnl, expected, atol=0.01)


def test_variance_not_mse_and_shift_invariant():
    x = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float64)
    assert torch.allclose(variance_objective(x, 1), variance_objective(x + 7, 1))
    assert not torch.allclose(variance_objective(x, 1), (x * x).mean())


def test_policy_receives_finite_gradients():
    c = Config()
    p = simulate(c, 64, 3)
    a = Actor(c)
    loss = variance_objective(rollout(a, c, p).pnl, c.multiplier * c.spot)
    loss.backward()
    assert all((x.grad is not None and torch.isfinite(x.grad).all() for x in a.parameters()))
    assert a.net[-1].weight.grad.abs().sum() > 0


def test_future_spot_changes_do_not_change_previous_actions():
    c = Config()
    a = Actor(c)
    with torch.no_grad():
        a.net[-1].weight.uniform_(-0.1, 0.1)
    p = simulate(c, 8, 123)
    q = Paths(p.spot.clone(), p.volatility.clone(), p.initial_put, p.tau, p.terminal_put, p.label)
    q.spot[:, 11:] *= 1.2
    q.volatility[:, 11:] *= 1.2
    aa = rollout(a, c, p, save_actions=True).actions
    bb = rollout(a, c, q, save_actions=True).actions
    assert torch.equal(aa[:, :11], bb[:, :11])


def test_unbiased_sample_variance():
    x = torch.tensor([2.0, 4.0, 8.0])
    assert np.isclose(variance_objective(x, 1).item(), np.var([2, 4, 8], ddof=1))


def test_negative_cost_rejected():
    c = Config()
    with pytest.raises(ValueError):
        rollout('delta', c, simulate(c, 2, 1), cost=-0.1)
