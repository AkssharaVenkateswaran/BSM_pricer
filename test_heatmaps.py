"""
Tests for heatmaps.py.

These cover the visualisation side of the team's core test 23
("Heatmap orientation: rows and columns match labelled axes") plus the
other requirements: matrix size, shared colour scale, strike line,
axis labels and HTML export.

"""

import numpy as np
import pytest

import heatmaps
from heatmaps import (
    GRID_SHAPE, STRIKE, MATURITY, RATE,
    build_heatmap, cell_index, compute_price_matrices, make_grids, save_html,
)
from pricing import bsm_price


@pytest.fixture(scope="module")
def data():
    S_values, sigma_values, S_grid, sigma_grid = make_grids()
    call, put = compute_price_matrices(S_grid, sigma_grid)
    return S_values, sigma_values, S_grid, sigma_grid, call, put


# ---------------------------------------------------------------- grid ----
def test_axis_values(data):
    S_values, sigma_values, *_ = data
    assert len(S_values) == 101
    assert S_values[0] == 50 and S_values[-1] == 150
    assert np.allclose(np.diff(S_values), 1.0)
    assert len(sigma_values) == 76
    assert sigma_values[0] == pytest.approx(0.05)
    assert sigma_values[-1] == pytest.approx(0.80)
    assert np.allclose(np.diff(sigma_values), 0.01)


def test_grids_are_rows_volatility_columns_spot(data):
    S_values, sigma_values, S_grid, sigma_grid, *_ = data
    assert S_grid.shape == sigma_grid.shape == GRID_SHAPE == (76, 101)
    # Along a row the stock price changes; the volatility stays the same.
    assert np.array_equal(S_grid[0], S_values)
    assert np.all(sigma_grid[3] == sigma_values[3])
    # Down a column the volatility changes; the stock price stays the same.
    assert np.array_equal(sigma_grid[:, 0], sigma_values)
    assert np.all(S_grid[:, 7] == S_values[7])


# ------------------------------------------------------------ matrices ----
def test_matrix_shape_and_count(data):
    *_, call, put = data
    assert call.shape == put.shape == (76, 101)
    assert call.size == put.size == 7676
    assert np.all(np.isfinite(call)) and np.all(np.isfinite(put))


def test_benchmark_cell_position_and_value(data):
    S_values, sigma_values, _, _, call, put = data
    row, col = cell_index(S_values, sigma_values, 100, 0.20)
    assert (row, col) == (15, 50)          # 20% is the 16th vol, 100 the 51st spot
    assert round(call[row, col], 2) == 4.49
    assert round(put[row, col], 2) == 3.49


def test_extreme_corners_are_where_they_should_be(data):
    *_, call, put = data
    # Call is dearest with the highest stock price and highest volatility.
    assert np.unravel_index(np.argmax(call), call.shape) == (75, 100)
    # Put is dearest with the lowest stock price and highest volatility.
    assert np.unravel_index(np.argmax(put), put.shape) == (75, 0)


def test_every_cell_matches_a_direct_price(data):
    S_values, sigma_values, _, _, call, put = data
    rng = np.random.default_rng(0)
    for _ in range(50):
        i = int(rng.integers(0, 76))
        j = int(rng.integers(0, 101))
        S, sigma = S_values[j], sigma_values[i]
        assert call[i, j] == pytest.approx(
            bsm_price(S, STRIKE, MATURITY, RATE, sigma, "call"), abs=1e-10)
        assert put[i, j] == pytest.approx(
            bsm_price(S, STRIKE, MATURITY, RATE, sigma, "put"), abs=1e-10)


def test_put_call_parity_over_grid(data):
    _, _, S_grid, _, call, put = data
    residual = np.abs((call - put) - (S_grid - STRIKE * np.exp(-RATE * MATURITY)))
    assert residual.max() <= 1e-8


# ------------------------------------------------------------- figures ----
@pytest.fixture(scope="module")
def figures(data):
    S_values, sigma_values, _, _, call, put = data
    price_max = float(max(call.max(), put.max()))
    return (
        build_heatmap(call, S_values, sigma_values, "call", price_max),
        build_heatmap(put, S_values, sigma_values, "put", price_max),
    )


def test_figure_axes_match_matrix(data, figures):
    """Core test 23: x = spot (columns), y = volatility % (rows)."""
    S_values, sigma_values, _, _, call, put = data
    for fig, matrix in zip(figures, (call, put)):
        trace = fig.data[0]
        assert np.asarray(trace.z).shape == (76, 101)
        assert np.array_equal(np.asarray(trace.z), matrix)
        assert np.allclose(np.asarray(trace.x), S_values)
        assert np.allclose(np.asarray(trace.y), sigma_values * 100)
        # Cell (row i, column j) must sit at x = S_values[j], y = sigma_i %.
        i, j = 15, 50
        assert trace.x[j] == 100
        assert trace.y[i] == pytest.approx(20)
        assert trace.z[i][j] == matrix[i, j]


def test_call_and_put_are_separate_figures(figures):
    call_fig, put_fig = figures
    assert "call" in call_fig.layout.title.text.lower()
    assert "put" in put_fig.layout.title.text.lower()
    assert "call" in call_fig.data[0].hovertemplate.lower()
    assert "put" in put_fig.data[0].hovertemplate.lower()


def test_shared_colour_scale(data, figures):
    *_, call, put = data
    call_fig, put_fig = figures
    top = max(call.max(), put.max())
    for fig in figures:
        assert fig.data[0].zmin == 0
        assert fig.data[0].zmax == pytest.approx(top)
    assert call_fig.data[0].colorscale == put_fig.data[0].colorscale


def test_strike_line_at_100(figures):
    for fig in figures:
        vlines = [s for s in fig.layout.shapes if s.x0 == STRIKE and s.x1 == STRIKE]
        assert len(vlines) >= 1
        assert any("Strike" in a.text and a.x == STRIKE for a in fig.layout.annotations)


def test_axis_labels_and_units(figures):
    for fig in figures:
        assert "Stock price" in fig.layout.xaxis.title.text
        assert "£" in fig.layout.xaxis.title.text
        assert "volatility" in fig.layout.yaxis.title.text.lower()
        assert "%" in fig.layout.yaxis.title.text
        assert "£" in fig.data[0].colorbar.title.text
        assert "per share" in fig.data[0].colorbar.title.text
        assert "not profit or loss" in fig.layout.title.text


def test_hover_shows_two_decimals_in_pounds(figures):
    for fig in figures:
        assert "£%{z:.2f}" in fig.data[0].hovertemplate


# -------------------------------------------------------------- export ----
@pytest.mark.parametrize("offline", [False, True])
def test_save_html(tmp_path, figures, offline):
    path = save_html(figures[0], tmp_path / "x" / "call_heatmap.html",
                     "call_heatmap", offline=offline)
    text = path.read_text(encoding="utf-8")
    assert text.lstrip().lower().startswith("<html") or "<!doctype html" in text.lower()
    # Plotly stores non-ASCII characters as JSON escapes (\u00a3 = £, \u03c3 = σ).
    assert ("£" in text or "\\u00a3" in text)
    assert ("σ" in text or "\\u03c3" in text)
    if offline:
        assert len(text) > 1_000_000        # plotly.js is embedded
    else:
        assert "cdn.plot.ly" in text


@pytest.mark.parametrize("offline", [False, True])
def test_regenerating_gives_identical_files(tmp_path, figures, offline):
    """Re-running must not change the files (otherwise Git shows them as modified)."""
    a = save_html(figures[0], tmp_path / "a.html", "call_heatmap", offline=offline)
    b = save_html(figures[0], tmp_path / "b.html", "call_heatmap", offline=offline)
    assert a.read_bytes() == b.read_bytes()


def test_main_writes_both_files(tmp_path, capsys):
    heatmaps.main(["--outdir", str(tmp_path)])
    assert (tmp_path / "call_heatmap.html").is_file()
    assert (tmp_path / "put_heatmap.html").is_file()
    out = capsys.readouterr().out
    assert "7,676" in out
    assert "parity residual" in out


def test_bad_option_type_rejected(data):
    S_values, sigma_values, _, _, call, _ = data
    with pytest.raises(ValueError):
        build_heatmap(call, S_values, sigma_values, "straddle", 50)