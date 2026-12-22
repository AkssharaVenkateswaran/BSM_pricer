"""
greek_heatmaps.py - extension.

What this file does
-------------------
Same idea as heatmaps.py, but instead of the option PRICE each cell shows a
"Greek": how sensitive the price is to something that moves.

    delta : price change when the stock rises by 1 pound
    vega  : price change when volatility rises by 1 percentage point
    gamma : change in delta when the stock rises by 1 pound
    theta : price lost per calendar day as time passes
    rho   : price change when the interest rate rises by 1 percentage point

The plan asks for delta and vega first, so those are the default. The others
use exactly the same code and are switched on with --all.

Uses the same grid as the price heatmaps (101 stock prices x 76 volatilities),
the same fixed settings (K = 100, T = 0.25, r = 4%), and Member 1's
functions in greeks.py.


Units
-----
greeks.py returns vega and rho per 1.00 (= 100 percentage points) and theta per
year. Those numbers are awkward to read, so this file converts them: vega and
rho per 1 percentage point, theta per calendar day. The conversion factor is
stored with each Greek in GREEKS below, and the colour bar says which unit is
used.
"""

import argparse
from pathlib import Path

import numpy as np
import plotly.graph_objects as go

from greeks import bsm_delta, bsm_gamma, bsm_rho, bsm_theta, bsm_vega
from heatmaps import (
    GRID_SHAPE, MATURITY, RATE, STRIKE, cell_index, make_grids, save_html,
)

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs" / "greeks"

# One entry per Greek.
#   func  : Member 1's function
#   scale : multiplies the raw value to give the displayed unit
#   same  : True if call and put are identical, so one chart is enough
#   fmt   : number format for the hover text
GREEKS = {
    "delta": dict(
        func=bsm_delta, scale=1.0, same=False, fmt=".3f",
        label="Delta", unit="change in price per £1 rise in stock",
        meaning="how much the option price changes when the stock rises by £1",
    ),
    "vega": dict(
        func=bsm_vega, scale=0.01, same=True, fmt=".3f",
        label="Vega", unit="£ per 1 pp rise in volatility",
        meaning="how much the option price changes when volatility rises by 1 percentage point",
    ),
    "gamma": dict(
        func=bsm_gamma, scale=1.0, same=True, fmt=".4f",
        label="Gamma", unit="change in delta per £1 rise in stock",
        meaning="how much delta changes when the stock rises by £1",
    ),
    "theta": dict(
        func=bsm_theta, scale=1 / 365, same=False, fmt=".4f",
        label="Theta", unit="£ per calendar day",
        meaning="how much value the option loses each calendar day as time passes",
    ),
    "rho": dict(
        func=bsm_rho, scale=0.01, same=False, fmt=".4f",
        label="Rho", unit="£ per 1 pp rise in interest rate",
        meaning="how much the option price changes when the interest rate rises by 1 percentage point",
    ),
}
DEFAULT_GREEKS = ["delta", "vega"]


# --------------------------------------------------------------------------
# Matrices
# --------------------------------------------------------------------------
def compute_greek_matrices(name, S_grid, sigma_grid,
                           K=STRIKE, T=MATURITY, r=RATE):
    """
    Compute the (76, 101) matrices for one Greek, in display units.

    Returns {"call": ..., "put": ...}, or {"both": ...} when call and put are
    identical (vega, gamma).
    """
    spec = GREEKS[name]
    kinds = ("call",) if spec["same"] else ("call", "put")
    out = {}
    for kind in kinds:
        matrix = spec["func"](S_grid, K, T, r, sigma_grid, kind) * spec["scale"]
        if matrix.shape != GRID_SHAPE:
            raise ValueError(f"{name} {kind}: shape {matrix.shape}, expected {GRID_SHAPE}")
        if not np.all(np.isfinite(matrix)):
            raise ValueError(f"{name} {kind}: non-finite values")
        out["both" if spec["same"] else kind] = matrix
    return out


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
def build_greek_heatmap(matrix, S_values, sigma_values, name, key,
                        zmin, zmax, K=STRIKE, T=MATURITY, r=RATE):
    """
    One heatmap. key is "call", "put" or "both".
    zmin / zmax give the colour range; pass the same values for the call and
    put figures of one Greek so their colours are comparable.
    """
    spec = GREEKS[name]
    sigma_percent = np.round(np.asarray(sigma_values) * 100, 6)
    who = {"call": "call", "put": "put", "both": "call and put (identical)"}[key]

    heat = go.Heatmap(
        z=matrix, x=S_values, y=sigma_percent,
        zmin=zmin, zmax=zmax,
        colorscale="Viridis", zsmooth=False,
        colorbar=dict(
            title=dict(text=f"{spec['label']}<br>({spec['unit']})"),
        ),
        hovertemplate=(
            "Stock price S: £%{x:.0f}<br>"
            "Volatility σ: %{y:.1f}%<br>"
            f"{spec['label']}: <b>%{{z:{spec['fmt']}}}</b>"
            "<extra></extra>"
        ),
    )
    fig = go.Figure(data=heat)

    fig.add_vline(x=K, line=dict(color="black", width=4))
    fig.add_vline(x=K, line=dict(color="white", width=1.5, dash="dash"))
    fig.add_annotation(
        x=K, y=1, xref="x", yref="paper", yanchor="bottom",
        showarrow=False, text=f"Strike K = £{K:g}",
    )

    fig.update_layout(
        template="plotly_white",
        title=dict(
            text=(
                f"<b>European {who} {spec['label'].lower()} (Black-Scholes-Merton)</b>"
                f"<br><sup>{spec['label']} = {spec['meaning']} · "
                f"K = £{K:g} · T = {T:g} years · r = {r:.0%}</sup>"
            ),
            x=0.01,
        ),
        xaxis=dict(title="Stock price S (£)", tickprefix="£", dtick=10),
        yaxis=dict(title="Annual volatility σ (%)", ticksuffix="%", dtick=5),
        margin=dict(t=120),
        height=650,
    )
    return fig


def build_greek_figures(name, matrices, S_values, sigma_values):
    """
    Build all figures for one Greek (one or two), with a shared colour range.
    Returns {key: figure}.
    """
    zmin = float(min(m.min() for m in matrices.values()))
    zmax = float(max(m.max() for m in matrices.values()))
    return {
        key: build_greek_heatmap(m, S_values, sigma_values, name, key, zmin, zmax)
        for key, m in matrices.items()
    }


def file_name(name, key):
    return f"{name}_heatmap" if key == "both" else f"{name}_{key}_heatmap"


# --------------------------------------------------------------------------
# Spot checks
# --------------------------------------------------------------------------
def spot_check_lines(name, matrices, S_values, sigma_values,
                     K=STRIKE, T=MATURITY, r=RATE):
    """Compare a few cells with direct calls of the Greek function."""
    spec = GREEKS[name]
    lines, ok_all = [], True
    for S, sigma in [(100, 0.20), (80, 0.30), (120, 0.30), (100, 0.80)]:
        i, j = cell_index(S_values, sigma_values, S, sigma)
        parts, ok = [], True
        for key, m in matrices.items():
            kind = "call" if key == "both" else key
            direct = spec["func"](S, K, T, r, sigma, kind) * spec["scale"]
            ok = ok and bool(np.isclose(m[i, j], direct, atol=1e-10))
            parts.append(f"{key} {m[i, j]:+.4f}")
        ok_all = ok_all and ok
        lines.append(f"  S={S:>3}, σ={sigma:>4.0%}: {', '.join(parts)}   "
                     f"{'ok' if ok else 'MISMATCH'}")
    return lines, ok_all


# --------------------------------------------------------------------------
# Run
# --------------------------------------------------------------------------
def main(argv=None):
    parser = argparse.ArgumentParser(description="Generate Greek heatmaps.")
    parser.add_argument("--greeks", nargs="+", choices=list(GREEKS),
                        help="which Greeks to draw (default: delta vega)")
    parser.add_argument("--all", action="store_true",
                        help="draw all five Greeks")
    parser.add_argument("--outdir", default=str(OUTPUT_DIR))
    parser.add_argument("--offline", action="store_true",
                        help="embed plotly.js (about 5 MB per file)")
    args = parser.parse_args(argv)

    names = list(GREEKS) if args.all else (args.greeks or DEFAULT_GREEKS)

    S_values, sigma_values, S_grid, sigma_grid = make_grids()
    outdir = Path(args.outdir)
    failed = False

    for name in names:
        matrices = compute_greek_matrices(name, S_grid, sigma_grid)
        figures = build_greek_figures(name, matrices, S_values, sigma_values)
        for key, fig in figures.items():
            fname = file_name(name, key)
            path = save_html(fig, outdir / f"{fname}.html", fname, args.offline)
            print(f"saved {path}")

        print(f"{GREEKS[name]['label']} ({GREEKS[name]['unit']})")
        for key, m in matrices.items():
            print(f"  {key}: shape {m.shape}, min {m.min():+.4f}, max {m.max():+.4f}")
        lines, ok = spot_check_lines(name, matrices, S_values, sigma_values)
        print("\n".join(lines))
        failed = failed or not ok

    if failed:
        raise SystemExit("A spot check failed - check units or orientation.")


if __name__ == "__main__":
    main()