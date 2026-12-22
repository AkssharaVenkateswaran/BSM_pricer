"""
What this file does
-------------------
1. Builds the stock-price / volatility grid agreed in the team spec.
2. Feeds the grid into Member 1's ``bsm_price`` to get two price matrices
   (one for calls, one for puts), each of shape (76, 101).
3. Draws each matrix as a Plotly heatmap and saves it as an HTML file.


Reading a heatmap
-----------------
* x-axis: stock price S (GBP).   * y-axis: annual volatility sigma (%).
* Colour: the model price of the option, in GBP per share.
  It is a theoretical price, NOT profit or loss.
* Both heatmaps share ONE colour scale, so the same colour means the same
  price on the call chart and on the put chart.
* The dashed vertical line marks the strike K.

Fixed settings (team spec, sections 1 and 5)
--------------------------------------------
Strike K = 100, maturity T = 0.25 years, rate r = 4% (continuous),
European options, no dividends.
"""

import argparse
from pathlib import Path

import numpy as np
import plotly.graph_objects as go

from pricing import bsm_price

# --------------------------------------------------------------------------
# Experiment settings (not default arguments of bsm_price, per the spec)
# --------------------------------------------------------------------------
STRIKE = 100.0
MATURITY = 0.25      # years
RATE = 0.04          # annual, continuously compounded, as a decimal

SPOT_MIN, SPOT_MAX, SPOT_POINTS = 50, 150, 101        # GBP, 1-pound steps
VOL_MIN, VOL_MAX, VOL_POINTS = 0.05, 0.80, 76         # decimals, 1-point steps

GRID_SHAPE = (VOL_POINTS, SPOT_POINTS)                # (76, 101): rows = vol

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"


# --------------------------------------------------------------------------
# Step 1: the grid
# --------------------------------------------------------------------------
def make_grids():
    """
    Return the axis values and the 2-D grids built from them.

    S_values       : 101 stock prices, 50, 51, ..., 150
    sigma_values   : 76 volatilities, 0.05, 0.06, ..., 0.80
    S_grid, sigma_grid : both of shape (76, 101).
        Row i / column j of each grid holds the volatility / stock price for
        that cell, so rows = volatility and columns = stock price.
    """
    S_values = np.linspace(SPOT_MIN, SPOT_MAX, SPOT_POINTS)
    sigma_values = np.linspace(VOL_MIN, VOL_MAX, VOL_POINTS)
    S_grid, sigma_grid = np.meshgrid(S_values, sigma_values)  # default "xy"
    return S_values, sigma_values, S_grid, sigma_grid


# --------------------------------------------------------------------------
# Step 2: the price matrices
# --------------------------------------------------------------------------
def compute_price_matrices(S_grid, sigma_grid,
                           K=STRIKE, T=MATURITY, r=RATE):
    """Price every cell of the grid. Returns (call_prices, put_prices)."""
    call = bsm_price(S_grid, K, T, r, sigma_grid, "call")
    put = bsm_price(S_grid, K, T, r, sigma_grid, "put")

    for name, matrix in (("call", call), ("put", put)):
        if matrix.shape != GRID_SHAPE:
            raise ValueError(
                f"{name} matrix has shape {matrix.shape}, "
                f"expected {GRID_SHAPE}"
            )
        if not np.all(np.isfinite(matrix)):
            raise ValueError(f"{name} matrix contains non-finite prices")

    return call, put


def cell_index(S_values, sigma_values, S, sigma):
    """
    Find (row, column) in the matrices for a given stock price and volatility
    (volatility as a decimal). Used for spot checks and tests.
    """
    row = int(np.argmin(np.abs(np.asarray(sigma_values) - sigma)))
    col = int(np.argmin(np.abs(np.asarray(S_values) - S)))
    return row, col


# --------------------------------------------------------------------------
# Step 3: the figures
# --------------------------------------------------------------------------
def build_heatmap(prices, S_values, sigma_values, option_type, price_max,
                  K=STRIKE, T=MATURITY, r=RATE):
    """
    Build one Plotly heatmap.

    prices      : (76, 101) matrix of model prices
    option_type : "call" or "put"
    price_max   : top of the colour scale; pass the SAME value for the call
                  and put figures so their colours are comparable.
    """
    if option_type not in ("call", "put"):
        raise ValueError("option_type must be 'call' or 'put'")

    sigma_percent = np.round(np.asarray(sigma_values) * 100, 6)  # 5, 6, ... 80
    kind = option_type.capitalize()

    heat = go.Heatmap(
        z=prices,
        x=S_values,
        y=sigma_percent,
        zmin=0,
        zmax=price_max,
        colorscale="Viridis",
        zsmooth=False,
        colorbar=dict(
            title=dict(text="Model price<br>(£ per share)"),
            tickprefix="£",
        ),
        hovertemplate=(
            "Stock price S: £%{x:.0f}<br>"
            "Volatility σ: %{y:.1f}%<br>"
            f"{kind} price: <b>£%{{z:.2f}}</b>"
            "<extra></extra>"
        ),
    )

    fig = go.Figure(data=heat)

    # Strike reference line: dark line underneath + white dashed line on top,
    # so it stays visible on both the dark and the bright colours.
    fig.add_vline(x=K, line=dict(color="black", width=4))
    fig.add_vline(x=K, line=dict(color="white", width=1.5, dash="dash"))
    fig.add_annotation(
        x=K, y=1, xref="x", yref="paper",
        yanchor="bottom", showarrow=False,
        text=f"Strike K = £{K:g}",
    )

    fig.update_layout(
        template="plotly_white",
        title=dict(
            text=(
                f"<b>European {option_type} option price (Black-Scholes-Merton)</b>"
                f"<br><sup>K = £{K:g} · T = {T:g} years · r = {r:.0%} · "
                "each cell is a model price per share, not profit or loss"
                "</sup>"
            ),
            x=0.01,
        ),
        xaxis=dict(title="Stock price S (£)", tickprefix="£", dtick=10),
        yaxis=dict(title="Annual volatility σ (%)", ticksuffix="%", dtick=5),
        margin=dict(t=120),
        height=650,
    )
    return fig


# --------------------------------------------------------------------------
# Step 4: saving
# --------------------------------------------------------------------------
def save_html(fig, path, name, offline=False):
    """
    Save a figure as an HTML page.

    offline=False : small file; the browser downloads plotly.js from a CDN,
                    so it needs internet to open.
    offline=True  : plotly.js is embedded (about 5 MB), works with no internet.
    """
    html = fig.to_html(
        include_plotlyjs=True if offline else "cdn",
        full_html=True,
        # A fixed id makes the file identical every time it is regenerated.
        # Plotly otherwise invents a random id, so Git would show the file as
        # changed after every run even though the chart is the same.
        div_id=name,
        config={
            "displaylogo": False,
            # The camera icon in the plot toolbar downloads a sharp PNG.
            "toImageButtonOptions": {
                "format": "png", "filename": name, "scale": 2,
            },
        },
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Write as UTF-8 explicitly. The embedded plotly.js contains non-ASCII
    # characters, and Windows would otherwise use a different default encoding.
    path.write_text(html, encoding="utf-8")
    return path


# --------------------------------------------------------------------------
# Spot checks (to compare with Member 3)
# --------------------------------------------------------------------------
SPOT_CHECKS = [
    (100, 0.20),   # the masterclass benchmark: call 4.49, put 3.49
    (50, 0.05),    # far out-of-the-money call, deep in-the-money put
    (150, 0.05),   # deep in-the-money call, far out-of-the-money put
    (100, 0.80),   # at the strike, very volatile
    (90, 0.30),
    (110, 0.30),
]


def spot_check_report(S_values, sigma_values, call, put,
                      K=STRIKE, T=MATURITY, r=RATE):
    """
    Look up a few cells in the matrices and compare each with a direct
    single-number call of bsm_price. Returns (text_lines, all_ok).
    """
    lines = [f"{'S':>6} {'sigma':>6} {'call':>9} {'put':>9}  matches direct price?"]
    all_ok = True
    for S, sigma in SPOT_CHECKS:
        i, j = cell_index(S_values, sigma_values, S, sigma)
        c_direct = bsm_price(S, K, T, r, sigma, "call")
        p_direct = bsm_price(S, K, T, r, sigma, "put")
        ok = bool(np.isclose(call[i, j], c_direct, atol=1e-8)
                  and np.isclose(put[i, j], p_direct, atol=1e-8))
        all_ok = all_ok and ok
        lines.append(
            f"{S:>6} {sigma:>6.0%} {call[i, j]:>9.2f} {put[i, j]:>9.2f}  "
            f"{'yes' if ok else 'NO'}"
        )
    return lines, all_ok


# --------------------------------------------------------------------------
# Run everything
# --------------------------------------------------------------------------
def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Generate the BSM call and put price heatmaps."
    )
    parser.add_argument(
        "--outdir", default=str(OUTPUT_DIR),
        help="folder for the HTML files (default: ./outputs)",
    )
    parser.add_argument(
        "--offline", action="store_true",
        help="embed plotly.js so the HTML works without internet (~5 MB each)",
    )
    args = parser.parse_args(argv)

    S_values, sigma_values, S_grid, sigma_grid = make_grids()
    call, put = compute_price_matrices(S_grid, sigma_grid)

    # One shared colour scale for both charts.
    price_max = float(max(call.max(), put.max()))

    outdir = Path(args.outdir)
    for option_type, matrix in (("call", call), ("put", put)):
        fig = build_heatmap(matrix, S_values, sigma_values,
                            option_type, price_max)
        name = f"{option_type}_heatmap"
        path = save_html(fig, outdir / f"{name}.html", name, args.offline)
        print(f"saved {path}")

    # Summary for the terminal
    print()
    print(f"call matrix: shape {call.shape}, {call.size:,} prices, "
          f"min £{call.min():.2f}, max £{call.max():.2f}")
    print(f"put matrix : shape {put.shape}, {put.size:,} prices, "
          f"min £{put.min():.2f}, max £{put.max():.2f}")
    print(f"shared colour scale: £0 to £{price_max:.2f}")

    residual = np.max(np.abs((call - put) - (S_grid - STRIKE * np.exp(-RATE * MATURITY))))
    print(f"max put-call parity residual over the grid: {residual:.2e}")

    print("\nSpot checks:")
    lines, ok = spot_check_report(S_values, sigma_values, call, put)
    print("\n".join(lines))
    if not ok:
        raise SystemExit("A spot check failed - matrix orientation or pricing is wrong.")


if __name__ == "__main__":
    main()