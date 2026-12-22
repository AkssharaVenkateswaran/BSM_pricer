
import pytest
import numpy as np

from greeks import bsm_theta, bsm_rho


def test_zero_volatility_call_theta():
    result = bsm_theta(120, 100, 0.25, 0.04, 0, "call")
    assert result == pytest.approx(-3.9602, abs=0.001)


def test_zero_volatility_call_rho():
    result = bsm_rho(120, 100, 0.25, 0.04, 0, "call")
    assert result == pytest.approx(24.75124584, abs=0.001)


def test_zero_volatility_put_theta():
    result = bsm_theta(80, 100, 0.25, 0.04, 0, "put")
    assert result == pytest.approx(3.9602, abs=0.001)


def test_zero_volatility_put_rho():
    result = bsm_rho(80, 100, 0.25, 0.04, 0, "put")
    assert result == pytest.approx(-24.75124584, abs=0.001)


def test_zero_volatility_out_of_money_call():
    assert bsm_theta(80, 100, 0.25, 0.04, 0, "call") == 0
    assert bsm_rho(80, 100, 0.25, 0.04, 0, "call") == 0


def test_zero_volatility_out_of_money_put():
    assert bsm_theta(120, 100, 0.25, 0.04, 0, "put") == 0
    assert bsm_rho(120, 100, 0.25, 0.04, 0, "put") == 0
