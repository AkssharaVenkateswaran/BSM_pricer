import pytest
from pricing import bsm_price

def test_string_input():
    with pytest.raises(TypeError):
        bsm_price("100", 100, 0.25, 0.04, 0.20, "call")

def test_negative_spot():
    with pytest.raises(ValueError):
        bsm_price(-100, 100, 0.25, 0.04, 0.20, "call")

def test_negative_strike():
    with pytest.raises(ValueError):
        bsm_price(100, -100, 0.25, 0.04, 0.20, "call")

def test_negative_maturity():
    with pytest.raises(ValueError):
        bsm_price(100, 100, -0.25, 0.04, 0.20, "call")

def test_negative_volatility():
    with pytest.raises(ValueError):
        bsm_price(100, 100, 0.25, 0.04, -0.20, "call")

def test_invalid_option_type():
    with pytest.raises(ValueError):
        bsm_price(100, 100, 0.25, 0.04, 0.20, "invalid")

def test_nan_rate():
    with pytest.raises(ValueError):
        bsm_price(100, 100, 0.25, float("nan"), 0.20, "call")