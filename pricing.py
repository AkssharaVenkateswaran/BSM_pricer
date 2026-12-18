
"""
Black-Scholes-Merton European option pricing engine.

Assumptions:
- European options
- No dividends
- Continuously compounded risk-free interest rate
- Annualised volatility
- Prices returned in GBP per share
"""

import numpy as np
from scipy.stats import norm


def _validate_inputs(S, K, T, r, sigma, option_type):
    """Validate inputs and convert numerical values to float64 arrays."""

    if not isinstance(option_type, str):
        raise TypeError("option_type must be a string")

    if option_type not in ("call", "put"):
        raise ValueError("option_type must be 'call' or 'put'")

    inputs = {
        "S": S,
        "K": K,
        "T": T,
        "r": r,
        "sigma": sigma
    }

    arrays = {}

    for name, value in inputs.items():
        array = np.asarray(value)

        # Accept real integer and floating-point values.
        # Reject booleans, strings, complex numbers and objects.
        if array.dtype.kind not in ("i", "u", "f"):
            raise TypeError(f"{name} must contain real numeric values")

        array = array.astype(np.float64)

        if not np.all(np.isfinite(array)):
            raise ValueError(f"{name} must contain only finite values")

        arrays[name] = array

    if np.any(arrays["S"] <= 0):
        raise ValueError("Stock price S must be positive")

    if np.any(arrays["K"] <= 0):
        raise ValueError("Strike price K must be positive")

    if np.any(arrays["T"] < 0):
        raise ValueError("Maturity T cannot be negative")

    if np.any(arrays["sigma"] < 0):
        raise ValueError("Volatility sigma cannot be negative")

    try:
        S, K, T, r, sigma = np.broadcast_arrays(
            arrays["S"],
            arrays["K"],
            arrays["T"],
            arrays["r"],
            arrays["sigma"]
        )
    except ValueError as exc:
        raise ValueError(
            "Numerical inputs must have broadcastable shapes"
        ) from exc

    return S, K, T, r, sigma


def bsm_price(S, K, T, r, sigma, option_type):
    """
    Calculate the theoretical European call or put price.

    Parameters
    ----------
    S : float or array-like
        Current stock price.
    K : float or array-like
        Strike price.
    T : float or array-like
        Time to expiry in years.
    r : float or array-like
        Continuously compounded annual risk-free rate.
    sigma : float or array-like
        Annualised volatility as a decimal.
    option_type : str
        Either "call" or "put".

    Returns
    -------
    float or numpy.ndarray
        Theoretical option premium in GBP per share.

    Notes
    -----
    Numerical inputs may be scalars or broadcastable arrays.
    Zero maturity and zero volatility are handled separately.
    """

    S, K, T, r, sigma = _validate_inputs(
        S, K, T, r, sigma, option_type
    )

    # Allocate output array.
    price = np.empty(S.shape, dtype=np.float64)

    # Case 1: Option has expired.
    expiry = T == 0

    if option_type == "call":
        price[expiry] = np.maximum(
            S[expiry] - K[expiry], 0.0
        )
    else:
        price[expiry] = np.maximum(
            K[expiry] - S[expiry], 0.0
        )

    # Case 2: Positive maturity but zero volatility.
    deterministic = (T > 0) & (sigma == 0)

    discounted_strike = (
        K[deterministic]
        * np.exp(-r[deterministic] * T[deterministic])
    )

    if option_type == "call":
        price[deterministic] = np.maximum(
            S[deterministic] - discounted_strike, 0.0
        )
    else:
        price[deterministic] = np.maximum(
            discounted_strike - S[deterministic], 0.0
        )

    # Case 3: Standard BSM formula.
    regular = (T > 0) & (sigma > 0)

    if np.any(regular):

        s = S[regular]
        k = K[regular]
        t = T[regular]
        rate = r[regular]
        vol = sigma[regular]

        d1 = (
            np.log(s / k)
            + (rate + 0.5 * vol**2) * t
        ) / (vol * np.sqrt(t))

        d2 = d1 - vol * np.sqrt(t)

        discounted_k = k * np.exp(-rate * t)

        if option_type == "call":
            price[regular] = (
                s * norm.cdf(d1)
                - discounted_k * norm.cdf(d2)
            )

        else:
            price[regular] = (
                discounted_k * norm.cdf(-d2)
                - s * norm.cdf(-d1)
            )

    # Return a Python float for scalar inputs.
    if price.ndim == 0:
        return float(price)

    return price
