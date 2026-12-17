from dataclasses import dataclass
import math
import torch
from .config import Config
from .pricing import put_price_delta


@dataclass
class Paths:
    spot: torch.Tensor  # Shape: [episodes, steps + 1].
    volatility: torch.Tensor  # Annualized, observed before the next action.
    initial_put: torch.Tensor  # Price per option-share.
    tau: torch.Tensor  # Time to expiry in years.
    terminal_put: torch.Tensor  # Payoff per option-share.
    label: str

    @property
    def n(self):
        return self.spot.shape[0]

    def take(self, index):
        return Paths(
            self.spot[index],
            self.volatility[index],
            self.initial_put[index],
            self.tau[index],
            self.terminal_put[index],
            self.label
        )


def simulate(config: Config, n: int, seed: int, regime='mixed') -> Paths:
    """Draw GBM or compensated-jump paths; mixed regimes are fixed per episode."""
    if n < 2:
        raise ValueError('At least two paths are needed for variance estimation')
    g = torch.Generator(device='cpu').manual_seed(seed)
    regimes = {'gbm': 0, 'high_vol': 1, 'jump': 2, 'ood_jump': 3}
    if regime == 'mixed':
        cat = torch.randint(0, 3, (n,), generator=g)
    elif regime in regimes:
        cat = torch.full((n,), regimes[regime], dtype=torch.long)
    else:
        raise ValueError(f'Unknown regime {regime}')
    base = torch.tensor([0.45, 0.8, 0.45, 0.65])[cat]
    jump_p = torch.tensor([0.0, 0.0, 0.04, 0.08])[cat]
    jump_mu = torch.tensor([0.0, 0.0, -0.04, -0.06])[cat]
    jump_sd = torch.tensor([0.0, 0.0, 0.08, 0.13])[cat]
    post = torch.tensor([0.45, 0.8, 0.9, 1.2])[cat]
    compensation = torch.log1p(jump_p * (torch.exp(jump_mu + 0.5 * jump_sd ** 2) - 1))
    spot = torch.full((n, config.steps + 1), config.spot, dtype=torch.float32)
    vol = torch.empty_like(spot)
    vol[:, 0] = base
    for t in range(config.steps):
        jump = torch.rand(n, generator=g) < jump_p
        log_jump = jump * (jump_mu + jump_sd * torch.randn(n, generator=g))
        increment = (
            (config.rate - 0.5 * vol[:, t] ** 2) * config.dt
            + vol[:, t] * math.sqrt(config.dt) * torch.randn(n, generator=g)
            + log_jump
            - compensation
        )
        spot[:, t + 1] = spot[:, t] * torch.exp(increment)
        # A jump changes observed volatility only after its return is realized.
        vol[:, t + 1] = torch.where(jump, post, base + 0.85 * (vol[:, t] - base))
    tau = torch.arange(config.steps, -1, -1).float()[None, :].repeat(n, 1) * config.dt
    premium, _ = put_price_delta(spot[:, 0], config.strike, tau[:, 0], vol[:, 0], config.rate)
    payoff = (config.strike - spot[:, -1]).clamp_min(0)
    return Paths(spot, vol, premium, tau, payoff, regime)
