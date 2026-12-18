import numpy as np
from pricing import bsm_price
from greeks import bsm_delta, bsm_vega


def test_delta_matches_finite_difference():
    S, K, T, r, sigma = 100.0, 100.0, 0.25, 0.04, 0.20
    h = 1e-5

    for opt in ("call", "put"):
        fd = (bsm_price(S + h, K, T, r, sigma, opt) - bsm_price(S - h, K, T, r, sigma, opt)) / (2 * h)
        analytical = bsm_delta(S, K, T, r, sigma, opt)
        assert np.isclose(analytical, fd, atol=1e-6), f"{opt} delta mismatch: {analytical} vs {fd}"


def test_vega_matches_finite_difference():
    S, K, T, r, sigma = 100.0, 100.0, 0.25, 0.04, 0.20
    h = 1e-5

    for opt in ("call", "put"):
        fd = (bsm_price(S, K, T, r, sigma + h, opt) - bsm_price(S, K, T, r, sigma - h, opt)) / (2 * h)
        analytical = bsm_vega(S, K, T, r, sigma, opt)
        assert np.isclose(analytical, fd, atol=1e-6), f"{opt} vega mismatch: {analytical} vs {fd}"


def test_grid_broadcasting():
    S_grid, sigma_grid = np.meshgrid(np.linspace(50, 150, 101), np.linspace(0.05, 0.80, 76))
    assert bsm_delta(S_grid, 100, 0.25, 0.04, sigma_grid, "call").shape == (76, 101)
    assert bsm_vega(S_grid, 100, 0.25, 0.04, sigma_grid, "call").shape == (76, 101)