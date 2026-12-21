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

def bsm_gamma(S, K, T, r, sigma, option_type="call"):
    """
    Calculate European option Gamma (d^2 Price / dS^2).
    Identical for calls and puts.
    """
    S, K, T, r, sigma = _validate_inputs(S, K, T, r, sigma, option_type)
    gamma = np.zeros(S.shape, dtype=np.float64)

    regular = (T > 0) & (sigma > 0)
    if np.any(regular):
        s, k, t, rate, vol = S[regular], K[regular], T[regular], r[regular], sigma[regular]
        d1, _ = _d1_d2(s, k, t, rate, vol)
        gamma[regular] = norm.pdf(d1) / (s * vol * np.sqrt(t))

    return float(gamma) if gamma.ndim == 0 else gamma



def bsm_theta(S, K, T, r, sigma, option_type):
    """
    Calculate European option Theta (calendar-time decay).
    Returned per year. Divide by 365 (or 252 trading days)
    for daily theta.
    """
    S, K, T, r, sigma = _validate_inputs(S, K, T, r, sigma, option_type)
    theta = np.zeros(S.shape, dtype=np.float64)

    # Case 1: Standard BSM (T > 0 and sigma > 0)
    regular = (T > 0) & (sigma > 0)
    if np.any(regular):
        s, k, t, rate, vol = S[regular], K[regular], T[regular], r[regular], sigma[regular]
        d1, d2 = _d1_d2(s, k, t, rate, vol)

        first_term = -(s * norm.pdf(d1) * vol) / (2 * np.sqrt(t))
        discounted_k = k * np.exp(-rate * t)

        if option_type == "call":
            theta[regular] = first_term - rate * discounted_k * norm.cdf(d2)
        else:
            theta[regular] = first_term + rate * discounted_k * norm.cdf(-d2)

    # Case 2: Zero volatility (T > 0 and sigma == 0)
    deterministic = (T > 0) & (sigma == 0)
    if np.any(deterministic):
        s, k, t, rate = S[deterministic], K[deterministic], T[deterministic], r[deterministic]
        discounted_k = k * np.exp(-rate * t)

        if option_type == "call":
            itm = s > discounted_k
            values = np.where(itm, -rate * discounted_k, 0.0)
        else:
            itm = s < discounted_k
            values = np.where(itm, rate * discounted_k, 0.0)

        theta[deterministic] = values

    return float(theta) if theta.ndim == 0 else theta




def bsm_rho(S, K, T, r, sigma, option_type):
    """
    Calculate European option Rho (dPrice / dr).
    Returned per 1.00 (100 percentage point) move in r;
    divide by 100 for sensitivity per 1 percentage point.
    """
    S, K, T, r, sigma = _validate_inputs(S, K, T, r, sigma, option_type)
    rho = np.zeros(S.shape, dtype=np.float64)

    # Case 1: Standard BSM (T > 0 and sigma > 0)
    regular = (T > 0) & (sigma > 0)
    if np.any(regular):
        s, k, t, rate, vol = S[regular], K[regular], T[regular], r[regular], sigma[regular]
        _, d2 = _d1_d2(s, k, t, rate, vol)
        discounted_k = k * np.exp(-rate * t)

        if option_type == "call":
            rho[regular] = t * discounted_k * norm.cdf(d2)
        else:
            rho[regular] = -t * discounted_k * norm.cdf(-d2)

    # Case 2: Zero volatility (T > 0 and sigma == 0)
    deterministic = (T > 0) & (sigma == 0)
    if np.any(deterministic):
        s, k, t, rate = S[deterministic], K[deterministic], T[deterministic], r[deterministic]
        discounted_k = k * np.exp(-rate * t)

        if option_type == "call":
            values = np.where(s > discounted_k, t * discounted_k, 0.0)
        else:
            values = np.where(s < discounted_k, -t * discounted_k, 0.0)

        rho[deterministic] = values

    return float(rho) if rho.ndim == 0 else rho
