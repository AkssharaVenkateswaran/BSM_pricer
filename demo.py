
import numpy as np
from pricing import bsm_price


# Masterclass benchmark
S = 100
K = 100
T = 0.25
r = 0.04
sigma = 0.20

call = bsm_price(S, K, T, r, sigma, "call")
put = bsm_price(S, K, T, r, sigma, "put")

print("MASTERCLASS BENCHMARK")
print(f"Call: £{call:.2f}")
print(f"Put:  £{put:.2f}")


# Test negative interest rates
negative_rate_call = bsm_price(
    100, 100, 0.25, -0.04, 0.20, "call"
)

print("\nNEGATIVE INTEREST RATE")
print(f"Call: £{negative_rate_call:.2f}")


# Test zero maturity
print("\nZERO MATURITY")
print("Call:", bsm_price(120, 100, 0, 0.04, 0.20, "call"))
print("Put:", bsm_price(80, 100, 0, 0.04, 0.20, "put"))


# Test zero volatility
print("\nZERO VOLATILITY")
print(
    "Call:",
    bsm_price(100, 100, 0.25, 0.04, 0, "call")
)


# Test array inputs
print("\nARRAY INPUTS")

stock_prices = np.array([80, 90, 100, 110, 120])

call_prices = bsm_price(
    stock_prices, 100, 0.25, 0.04, 0.20, "call"
)

put_prices = bsm_price(
    stock_prices, 100, 0.25, 0.04, 0.20, "put"
)

print("Call prices:", call_prices)
print("Put prices:", put_prices)


# Test broadcasting for heatmaps
print("\nBROADCASTING")

S_values = np.linspace(50, 150, 101)
sigma_values = np.linspace(0.05, 0.80, 76)

S_grid, sigma_grid = np.meshgrid(
    S_values, sigma_values
)

call_grid = bsm_price(
    S_grid, 100, 0.25, 0.04, sigma_grid, "call"
)

put_grid = bsm_price(
    S_grid, 100, 0.25, 0.04, sigma_grid, "put"
)

print("Call grid shape:", call_grid.shape)
print("Put grid shape:", put_grid.shape)

