import torch
import numpy as np
from scipy.special import ndtr


def put_price_delta(spot, strike, tau, sigma, rate=0.0):
    """Torch price and delta, including a safe maturity limit."""
    spot = torch.as_tensor(spot)
    if not spot.is_floating_point():
        spot = spot.float()
    strike = torch.as_tensor(strike, dtype=spot.dtype, device=spot.device)
    tau = torch.as_tensor(tau, dtype=spot.dtype, device=spot.device)
    sigma = torch.as_tensor(sigma, dtype=spot.dtype, device=spot.device)
    safe_tau = tau.clamp_min(1e-10)
    vol_time = sigma.clamp_min(1e-08) * torch.sqrt(safe_tau)
    d1 = (torch.log(spot / strike) + (rate + 0.5 * sigma ** 2) * safe_tau) / vol_time
    d2 = d1 - vol_time
    cdf = lambda x: 0.5 * (1 + torch.erf(x / np.sqrt(2.0)))
    price = strike * torch.exp(-rate * safe_tau) * cdf(-d2) - spot * cdf(-d1)
    delta = cdf(d1) - 1
    terminal_delta = torch.where(spot < strike, -torch.ones_like(spot), torch.zeros_like(spot))
    return (
        torch.where(tau <= 0, (strike - spot).clamp_min(0), price.clamp_min(0)),
        torch.where(tau <= 0, terminal_delta, delta)
    )


def numpy_put_price_delta(spot, strike, tau, sigma, rate=0.0):
    s, k, t, v = np.broadcast_arrays(
        np.asarray(spot, float),
        np.asarray(strike, float),
        np.asarray(tau, float),
        np.asarray(sigma, float)
    )
    st = np.maximum(t, 1e-10)
    vt = np.maximum(v, 1e-08) * np.sqrt(st)
    d1 = (np.log(s / k) + (rate + 0.5 * v * v) * st) / vt
    p = k * np.exp(-rate * st) * ndtr(-(d1 - vt)) - s * ndtr(-d1)
    return (
        np.where(t <= 0, np.maximum(k - s, 0), np.maximum(p, 0)),
        np.where(t <= 0, -(s < k).astype(float), ndtr(d1) - 1)
    )
