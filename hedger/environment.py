from dataclasses import dataclass
import math
import torch
from .policy import choose_action


@dataclass
class Rollout:
    pnl: torch.Tensor  # Discounted terminal P&L, dollars per contract.
    costs: torch.Tensor  # Discounted execution costs, dollars per contract.
    turnover: torch.Tensor  # Shares traded, including liquidation.
    actions: torch.Tensor | None = None


def rollout(policy, config, paths, cost=None, band=0.05, save_actions=False):
    """Finance the put purchase and include all stock costs, including liquidation.

    Cash and inventory are per option-share; apply the contract multiplier once.
    """
    kappa = config.cost if cost is None else float(cost)
    if not math.isfinite(kappa) or kappa < 0:
        raise ValueError('Trading costs must be finite and nonnegative')
    n, width = paths.spot.shape
    steps = width - 1
    q = config.option_position
    cash = -q * paths.initial_put
    prev = torch.zeros_like(cash)
    costs = torch.zeros_like(cash)
    turnover = torch.zeros_like(cash)
    actions = []
    for t in range(steps):
        s = paths.spot[:, t]
        last_return = torch.zeros_like(s) if t == 0 else torch.log(s / paths.spot[:, t - 1])
        h = choose_action(
            policy,
            config,
            s,
            paths.tau[:, t],
            paths.volatility[:, t],
            paths.volatility[:, 0],
            prev,
            cash,
            last_return,
            kappa,
            t,
            band
        )
        trade = h - prev
        fee = kappa * s * trade.abs()
        cash = (cash - trade * s - fee) * math.exp(config.rate * config.dt)
        costs = costs + fee * math.exp(-config.rate * config.dt * t)
        turnover = turnover + trade.abs()
        prev = h
        if save_actions:
            actions.append(h)
    sT = paths.spot[:, -1]
    feeT = kappa * sT * prev.abs()
    terminal = cash + prev * sT - feeT + q * paths.terminal_put
    discount = math.exp(-config.rate * config.dt * steps)
    costs = costs + feeT * discount
    turnover = turnover + prev.abs()
    return Rollout(
        config.multiplier * terminal * discount,
        config.multiplier * costs,
        config.multiplier * turnover,
        torch.stack(actions, 1) if save_actions else None
    )


def variance_objective(pnl, scale):
    """Unbiased sample variance of normalized terminal P&L."""
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError('Variance normalization must be finite and positive')
    if pnl.numel() < 2:
        raise ValueError('Variance requires at least two independent episodes')
    return torch.var(pnl / scale, unbiased=True)
