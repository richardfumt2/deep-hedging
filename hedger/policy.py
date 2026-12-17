import torch
from torch import nn
from .pricing import put_price_delta
from .config import Config

FEATURES = [
    'log_moneyness_over_0.25',
    'tau_over_training_horizon',
    'volatility_over_0.5',
    'previous_unsigned_hedge',
    'cash_over_initial_spot',
    'last_log_return_over_0.05',
    'cost_over_0.001'
]


def features(config, spot, tau, vol, prev, cash, last_return, cost):
    return torch.stack(
        (
            torch.log(spot / config.strike) / 0.25,
            tau / (config.steps * config.dt),
            vol / 0.5,
            prev / config.option_position,
            cash / config.spot,
            last_return / 0.05,
            torch.full_like(spot, cost / 0.001),
        ),
        dim=-1
    )


class Actor(nn.Module):

    def __init__(self, config: Config, kind='residual'):
        super().__init__()
        if kind not in ('residual', 'direct', 'frozen_vol'):
            raise ValueError(kind)
        self.kind = kind
        self.limit = config.residual_limit
        self.net = nn.Sequential(
            nn.Linear(7, config.hidden),
            nn.Tanh(),
            nn.Linear(config.hidden, config.hidden),
            nn.Tanh(),
            nn.Linear(config.hidden, 1)
        )
        # Start residual policies at the analytic delta hedge.
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x, base):
        adjustment = self.net(x).squeeze(-1)
        if self.kind == 'direct':
            return torch.sigmoid(adjustment)
        return (base + self.limit * torch.tanh(adjustment)).clamp(0, 1)


def choose_action(policy, config, spot, tau, vol, vol_initial, prev, cash, last_return, cost, t, band=0.05):
    """Return signed shares per option-share unit; actual shares multiply by M."""
    q = config.option_position
    use_vol = (
        vol_initial
        if (policy == 'fixed_vol_delta' if isinstance(policy, str) else policy.kind == 'frozen_vol')
        else vol
    )
    _, delta = put_price_delta(spot, config.strike, tau, use_vol, config.rate)
    base = -delta
    if isinstance(policy, str):
        if policy == 'unhedged':
            return torch.zeros_like(spot)
        if policy == 'static':
            return q * base if t == 0 else prev
        if policy in ('delta', 'fixed_vol_delta'):
            return q * base
        if policy == 'band_delta':
            target = q * base
            return torch.where((target - prev).abs() > band, target, prev)
        raise ValueError(policy)
    x = features(config, spot, tau, use_vol, prev, cash, last_return, cost)
    return q * policy(x, base)
