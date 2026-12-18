"""
Analytical Black-Scholes-Merton Greeks for European options.

Assumptions:
- European options, no dividends
- Continuously compounded annual risk-free rate
- Annualised volatility as a decimal
"""

import numpy as np
from scipy.stats import norm
from pricing import _validate_inputs


def _d1_d2(S, K, T, r, sigma):
    """Compute BSM d1 and d2 for strictly positive T and sigma."""
    sqrt_t = np.sqrt(T)
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    return d1, d2


def bsm_delta(S, K, T, r, sigma, option_type):
    """Calculate European option Delta (dPrice / dS)."""
    S, K, T, r, sigma = _validate_inputs(S, K, T, r, sigma, option_type)
    delta = np.zeros(S.shape, dtype=np.float64)

    # Case 1: Expired (T == 0)
    expiry = T == 0
    if option_type == "call":
        delta[expiry] = np.where(S[expiry] > K[expiry], 1.0, 0.0)
    else:
        delta[expiry] = np.where(S[expiry] < K[expiry], -1.0, 0.0)

    # Case 2: Standard BSM (T > 0 and sigma > 0)
    regular = (T > 0) & (sigma > 0)
    if np.any(regular):
        d1, _ = _d1_d2(S[regular], K[regular], T[regular], r[regular], sigma[regular])
        delta[regular] = norm.cdf(d1) if option_type == "call" else norm.cdf(d1) - 1.0

    # Case 3: Deterministic (T > 0 and sigma == 0)
    deterministic = (T > 0) & (sigma == 0)
    if np.any(deterministic):
        discounted_k = K[deterministic] * np.exp(-r[deterministic] * T[deterministic])
        if option_type == "call":
            delta[deterministic] = np.where(S[deterministic] > discounted_k, 1.0, 0.0)
        else:
            delta[deterministic] = np.where(S[deterministic] < discounted_k, -1.0, 0.0)

    return float(delta) if delta.ndim == 0 else delta


def bsm_vega(S, K, T, r, sigma, option_type="call"):
    """
    Calculate European option Vega (dPrice / dsigma).
    Identical for calls and puts. Returned per 1.00 (100 pp) move in sigma;
    divide by 100 for sensitivity per 1 percentage point volatility change.
    """
    S, K, T, r, sigma = _validate_inputs(S, K, T, r, sigma, option_type)
    vega = np.zeros(S.shape, dtype=np.float64)

    regular = (T > 0) & (sigma > 0)
    if np.any(regular):
        s, k, t, rate, vol = S[regular], K[regular], T[regular], r[regular], sigma[regular]
        d1, _ = _d1_d2(s, k, t, rate, vol)
        vega[regular] = s * norm.pdf(d1) * np.sqrt(t)

    return float(vega) if vega.ndim == 0 else vega