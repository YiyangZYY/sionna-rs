"""Check diagnostics and plots against radio map powers and world coordinates."""

import math

import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch
from conftest import load

import sionna_rs.rt as rt


@pytest.fixture(autouse=True)
def no_window(monkeypatch):
    monkeypatch.setattr(plt, "show", lambda: pytest.fail("plot called show"))
    yield
    plt.close("all")


def _solve(output="full", **grid):
    scene = rt.Scene()
    scene.tx_array = rt.PlanarArray(1, 1)
    scene.set_transmitters([[-1, 0, 3], [1, 0, 3], [2, 2, 3]],
                           names=["west", "east", "north"], powers_dbm=[30., 30., 20.])
    options = dict(center=[0., 0., 0.], cell_size=[1., 1.], size=[3., 1.])
    return rt.RadioMapSolver()(scene, **(options | grid), output=output, max_depth=0,
                               tx_batch_size=1, cell_batch_size=2)


@pytest.mark.parametrize("output", ["full", "coverage"])
def test_budget_matches_sionna_multi_tx_fixture(output):
    data = load("rt/multi_tx.npz")
    scene = rt.Scene()
    scene.frequency, scene.temperature, scene.bandwidth = 3.5e9, 290., 20e6
    scene.set_transmitters(data["positions"], powers_dbm=data["powers_dbm"], arrays=rt.PlanarArray(1, 1))
    grid = rt.RadioMapSolver()(scene, center=[0., 0., 1.5], size=[24., 16.], cell_size=[4., 4.],
                               max_depth=0, tx_batch_size=2, cell_batch_size=5, output=output)
    for cell in np.ndindex(data["association"].shape):
        budget = grid.explain(grid.cell_centers[cell])
        row = int(data["association"][cell])
        assert budget["cell"] == cell
        assert budget["serving_tx"] == grid.tx_names[row]
        # The Sionna fixture uses ray sampling with a 5% power tolerance.
        rss = 10 * math.log10(data["strongest"][cell]) + 30
        sinr = 10 * math.log10(data["sinr"][row][cell])
        assert budget["rss_dbm"] == pytest.approx(rss, abs=.23)
        assert budget["sinr_db"] == pytest.approx(sinr, abs=.23)


def test_cell_budget_on_full_and_streaming_maps():
    full = _solve()
    reduced = _solve("coverage")
    budget = full.explain(position=[0., 0., 0.], top_k=1)
    assert budget["cell"] == (0, 1)
    assert budget["serving_tx"] == "west"
    assert budget["tx_power_dbm"] == pytest.approx(30.)
    assert budget["path_gain_db"] + 30 == pytest.approx(budget["rss_dbm"])
    assert len(budget["interferers"]) == 1
    assert budget["interferers"][0]["tx"] == "east"
    assert budget["interferers"][0]["rss_dbm"] == pytest.approx(budget["rss_dbm"])
    expected = full.rss[1:, 0, 1].sum()
    assert budget["interference_dbm"] == pytest.approx(10 * math.log10(expected) + 30)
    assert budget["noise_dbm"] == pytest.approx(10 * math.log10(full.thermal_noise_power) + 30)
    assert budget["sinr_db"] == pytest.approx(10 * math.log10(full.sinr[0, 0, 1]), abs=1e-6)
    summary = reduced.explain([0., 0., 0.])
    for key in ("noise_dbm", "interference_dbm", "rss_dbm", "sinr_db"):
        assert summary[key] == pytest.approx(budget[key], abs=1e-6)
    assert summary["interferers"] is None and summary["path_gain_db"] is None


@pytest.mark.parametrize("output", ["full", "coverage"])
def test_rotated_single_row_map_analysis(output):
    grid = _solve(output, orientation=[.7, .1, .2])
    assert grid.explain(grid.cell_centers[0, 2])["cell"] == (0, 2)
    with pytest.raises(ValueError, match="outside"):
        grid.explain([0., 0., 1.])
    with pytest.raises(ValueError, match="position"):
        grid.explain([0., 0.])
    with pytest.raises(ValueError, match="top_k"):
        grid.explain([0., 0., 0.], top_k=-1)
    fig, (left, right) = plt.subplots(1, 2)
    left.set_xlabel("Easting")
    assert grid.plot("interference", ax=left) is left
    assert left.get_xlabel() == "Easting"
    assert fig.axes[-1].get_ylabel() == "Interference [dBm]"
    expected = 10 * grid.transmitter_radio_map("interference").double().log10() + 30
    np.testing.assert_allclose(left.collections[0].get_array(), expected)
    assert grid.plot_cdf(ax=right, label="A") is right
    assert right.lines[0].get_label() == "A"
    np.testing.assert_allclose(right.lines[0].get_ydata(), np.arange(4) / 3)
    assert len(plt.get_fignums()) == 1
    fig.canvas.draw()


def test_diff_masks_undefined_ratios_and_outage_includes_muted_cells():
    before = _solve("coverage")
    after = _solve().with_tx_powers_dbm({"west": 33., "east": 33., "north": 23.})
    after.path_gain[:, 0, 2] = 0.
    fig, (left, right) = plt.subplots(1, 2)
    assert after.plot_diff(before, "rss", ax=left) is left
    delta = left.collections[0].get_array()
    np.testing.assert_allclose(delta.compressed(), 3., atol=1e-5)
    assert delta.mask.tolist() == [[False, False, True]]
    assert fig.axes[-1].get_ylabel() == "Δ RSS [dB]"
    assert after.plot_outage(-100, "rss", ax=right, colorbar=False) is right
    np.testing.assert_array_equal(right.collections[0].get_array(), [[0, 0, 1]])
    report = after.explain([1., 0., 0.])
    assert report["serving_tx"] is None and report["rss_dbm"] == -math.inf
    assert report["interferers"] == []
    fig.canvas.draw()


def test_invalid_comparisons_fail_before_drawing():
    _, ax = plt.subplots()
    grid = _solve(size=[1., 1.])
    for before in [_solve(size=[1., 1.], orientation=[.1, 0, 0]), _solve(), _solve(center=[1, 1, 1])]:
        with pytest.raises(ValueError, match="aligned"):
            grid.plot_diff(before, ax=ax)
    with pytest.raises(ValueError, match="aggregated"):
        grid.plot("interference", tx="west", ax=ax)
    with pytest.raises(ValueError, match="positive"):
        grid.with_tx_powers_dbm(dict.fromkeys(grid.tx_names, -torch.inf)).plot_cdf(ax=ax)
    with pytest.raises(ValueError, match="threshold"):
        grid.plot_outage(float("nan"), ax=ax)
    assert not ax.has_data()
