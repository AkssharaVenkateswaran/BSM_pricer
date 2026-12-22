"""
Tests for greek_heatmaps.py.
"""

import numpy as np
import pytest

import greek_heatmaps as gh
from greek_heatmaps import (
    GREEKS, build_greek_figures, compute_greek_matrices, file_name,
)
from greeks import bsm_rho, bsm_theta, bsm_vega
from heatmaps import cell_index, make_grids

BENCH = (100, 100, 0.25, 0.04, 0.20)   # S, K, T, r, sigma (Masterclass benchmark)


@pytest.fixture(scope="module")
def grid():
    return make_grids()                 # S_values, sigma_values, S_grid, sigma_grid


@pytest.fixture(scope="module")
def mats(grid):
    _, _, S_grid, sigma_grid = grid
    return {name: compute_greek_matrices(name, S_grid, sigma_grid) for name in GREEKS}


# ------------------------------------------------------------- matrices ----
@pytest.mark.parametrize("name", list(GREEKS))
def test_matrix_shape_keys_and_finite(mats, name):
    expected = {"both"} if GREEKS[name]["same"] else {"call", "put"}
    assert set(mats[name]) == expected
    for m in mats[name].values():
        assert m.shape == (76, 101)
        assert np.all(np.isfinite(m))


def test_delta_ranges_and_call_minus_put_is_one(mats):
    call, put = mats["delta"]["call"], mats["delta"]["put"]
    assert call.min() >= 0 and call.max() <= 1
    assert put.min() >= -1 and put.max() <= 0
    # Differentiating put-call parity with respect to S gives call - put = 1.
    assert np.allclose(call - put, 1.0, atol=1e-10)


def test_vega_and_gamma_are_never_negative(mats):
    assert mats["vega"]["both"].min() >= 0
    assert mats["gamma"]["both"].min() >= 0


def test_call_rho_positive_put_rho_negative(mats):
    assert mats["rho"]["call"].min() >= 0
    assert mats["rho"]["put"].max() <= 0


def test_call_theta_is_time_decay(mats):
    assert mats["theta"]["call"].max() <= 1e-12


def test_vega_is_largest_near_the_strike(grid, mats):
    S_values, sigma_values, *_ = grid
    row, col_k = cell_index(S_values, sigma_values, 100, 0.20)
    _, col_far = cell_index(S_values, sigma_values, 60, 0.20)
    v = mats["vega"]["both"]
    assert v[row, col_k] > 10 * v[row, col_far]


# ---------------------------------------------------------------- units ----
def test_benchmark_cell_in_display_units(grid, mats):
    S_values, sigma_values, *_ = grid
    i, j = cell_index(S_values, sigma_values, 100, 0.20)
    # Same numbers as the Masterclass Greek slide (rounded).
    assert round(mats["delta"]["call"][i, j], 2) == 0.56
    assert round(mats["gamma"]["both"][i, j], 3) == 0.039
    assert round(mats["theta"]["call"][i, j], 3) == -0.027      # per day
    assert round(mats["vega"]["both"][i, j], 2) == 0.20         # per 1 pp
    assert round(mats["rho"]["call"][i, j], 2) == 0.13          # per 1 pp


def test_unit_conversions_are_applied(grid, mats):
    S_values, sigma_values, *_ = grid
    i, j = cell_index(S_values, sigma_values, 100, 0.20)
    assert mats["vega"]["both"][i, j] == pytest.approx(bsm_vega(*BENCH, "call") / 100)
    assert mats["rho"]["call"][i, j] == pytest.approx(bsm_rho(*BENCH, "call") / 100)
    assert mats["theta"]["call"][i, j] == pytest.approx(bsm_theta(*BENCH, "call") / 365)


# -------------------------------------------------------------- figures ----
def test_figure_axes_match_matrix(grid, mats):
    S_values, sigma_values, *_ = grid
    figs = build_greek_figures("delta", mats["delta"], S_values, sigma_values)
    for key, fig in figs.items():
        trace = fig.data[0]
        assert np.array_equal(np.asarray(trace.z), mats["delta"][key])
        assert np.allclose(np.asarray(trace.x), S_values)
        assert np.allclose(np.asarray(trace.y), sigma_values * 100)
        assert trace.x[50] == 100 and trace.y[15] == pytest.approx(20)


def test_call_and_put_share_one_colour_range(grid, mats):
    S_values, sigma_values, *_ = grid
    figs = build_greek_figures("delta", mats["delta"], S_values, sigma_values)
    lo = min(mats["delta"]["call"].min(), mats["delta"]["put"].min())
    hi = max(mats["delta"]["call"].max(), mats["delta"]["put"].max())
    for fig in figs.values():
        assert fig.data[0].zmin == pytest.approx(lo)
        assert fig.data[0].zmax == pytest.approx(hi)


def test_identical_greeks_make_a_single_figure(grid, mats):
    S_values, sigma_values, *_ = grid
    figs = build_greek_figures("vega", mats["vega"], S_values, sigma_values)
    assert list(figs) == ["both"]
    assert file_name("vega", "both") == "vega_heatmap"
    assert file_name("delta", "call") == "delta_call_heatmap"


def test_labels_units_and_strike_line(grid, mats):
    S_values, sigma_values, *_ = grid
    for name in GREEKS:
        figs = build_greek_figures(name, mats[name], S_values, sigma_values)
        for fig in figs.values():
            assert "Stock price" in fig.layout.xaxis.title.text
            assert "volatility" in fig.layout.yaxis.title.text.lower()
            assert GREEKS[name]["unit"] in fig.data[0].colorbar.title.text
            assert any(s.x0 == 100 and s.x1 == 100 for s in fig.layout.shapes)
            assert any("Strike" in a.text for a in fig.layout.annotations)


# --------------------------------------------------------------- export ----
def test_default_run_makes_delta_and_vega_only(tmp_path):
    gh.main(["--outdir", str(tmp_path)])
    names = sorted(p.name for p in tmp_path.glob("*.html"))
    assert names == ["delta_call_heatmap.html", "delta_put_heatmap.html",
                     "vega_heatmap.html"]


def test_all_flag_makes_every_greek(tmp_path):
    gh.main(["--all", "--outdir", str(tmp_path)])
    # delta, theta, rho -> call + put (6 files); vega, gamma -> one each (2 files)
    assert len(list(tmp_path.glob("*.html"))) == 8


def test_unknown_greek_rejected(tmp_path):
    with pytest.raises(SystemExit):
        gh.main(["--greeks", "charm", "--outdir", str(tmp_path)])