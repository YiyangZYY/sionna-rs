"""Selected LoS changes against full solves and Sionna RT 2.2.1 cells."""

import pytest
import torch
from conftest import gpu, load

import sionna_rs.rt as rt


def _same(left, right):
    assert left.tx_names == right.tx_names
    for field in ("cell_ind", "rss", "interference", "sinr", "cell_centers", "tx_positions"):
        torch.testing.assert_close(getattr(left, field), getattr(right, field), atol=0., rtol=4e-6)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_only_changed_sectors_retrace_and_preserve_the_snapshot(device, monkeypatch):
    net = rt.Network.from_scene(rt.scenes.simple_street_canyon, device=device)
    array = rt.PlanarArray(1, 2, pattern="tr38901", device=device)
    net.add_sites([[-21, 2, 10], [10, 2, 12], [4, 1, 8]], arrays=array,
                  sectors=3, names=["a", "b", "c"], power_dbm=30.)
    grid = dict(center=[0, 0, 1.5], size=[36, 24], cell_size=[2, 2], tx_batch_size=2, cell_batch_size=43)
    w = torch.tensor([[.6, .8j]] * 9, device=device)
    base = net.coverage(precoding_vec=w, **grid)
    sweep = net.prepare(["a", "c"], precoding_vec=w, **grid)
    bvh = net.scene.bvh
    adjusted = w.clone()
    adjusted[7] = torch.tensor([.8j, -.6])
    with net.scene.temporary_transmitters():
        net.sites["a"].update(position=[-18, -3, 9], azimuth_deg=320., downtilt_deg=8.)
        net.sites["c"].power_dbm = 28.
        expected = net.coverage(precoding_vec=adjusted, **grid)
    calls = []
    original = rt.Scene.trace_occluded

    def trace(scene, origins, *args, **kwargs):
        assert scene.bvh is bvh
        calls.append(len(origins))
        return original(scene, origins, *args, **kwargs)

    monkeypatch.setattr(rt.Scene, "trace_occluded", trace)
    options = dict(positions={"a": [-18, -3, 9]}, azimuth_deg={"a": 320.},
                   downtilt_deg={"a": 8.}, beams={"c/1": adjusted[7]})
    _same(sweep.solve({"c": 28.}, **options), expected)
    assert sum(calls) == 4 * 18 * 12 and max(calls) <= 2 * 43
    assert net.scene.get("a/0").position.tolist() == [-21, 2, 10]
    calls.clear()
    _same(sweep.solve(), base)
    sweep.solve({"a/2": -torch.inf})
    assert not calls

    # Subsequent in-place edits must not leak into the prepared experiment.
    net.scene.frequency = 2.4e9
    net.sites["a"].update(position=[20., 20., 2.])
    net.scene.get("c/1").orientation.zero_()
    array.normalized_positions.zero_()
    w.zero_()
    _same(sweep.solve({"c": 28.}, **options), expected)


def test_original_positions_recover_sionna_map_with_mixed_arrays():
    data = load("rt/multi_tx.npz")
    net = rt.Network(temperature=290., bandwidth=20e6, frequency=3.5e9)
    net.add_sites([[0, 0, 8]] * 3, names=data["names"].tolist(), power_dbm=data["powers_dbm"],
                  arrays=[rt.PlanarArray(1, n) for n in (1, 2, 1)])
    sweep = net.prepare(list(net.sites), center=[0., 0., 1.5], size=[24., 16.], cell_size=[4., 4.],
                        precoding_vec="element", memory_budget="8KiB")
    restored = sweep.solve(positions=dict(zip(net.sites, data["positions"], strict=True)),
                           beams={"east": torch.tensor([1., 0.])})
    torch.testing.assert_close(restored.cell_ind, torch.from_numpy(data["association"]))
    torch.testing.assert_close(restored.rss, torch.from_numpy(data["strongest"]), atol=0., rtol=.05)


def test_retrace_preserves_named_beams_and_recovers_antenna_null():
    net = rt.Network()
    net.add_sites([[0, 0, 10], [10, 0, 10]], names=["a", "b"], arrays=rt.PlanarArray(1, 2))
    weights = {"a": torch.tensor([1., -1.]), "b": torch.tensor([.3, .1j])}
    grid = dict(center=[5., 0., 1.5], size=[1., 1.], cell_size=[1., 1.])
    sweep = net.prepare(["a", "b"], precoding_vec=weights, **grid)
    assert sweep.solve().cell_ind.item() == 1
    weights["a"] = torch.tensor([1., 1.])
    with net.scene.temporary_transmitters("b", positions=[8, 1, 10]):
        expected = net.coverage(precoding_vec=weights, **grid)
    weights["b"].zero_()
    actual = sweep.solve(positions={"b": [8, 1, 10]}, beams={"a": weights["a"]})
    assert actual.cell_ind.item() == 0
    _same(actual, expected)


def test_reject_ambiguous_or_invalid_changes_before_publishing():
    net = rt.Network()
    net.add_sites([[0, 0, 10], [10, 0, 10]], names=["a", "b"], sectors=2)
    sweep = net.prepare("a")
    for options in (dict(positions={"b": [1, 1, 1]}), dict(azimuth_deg={"a": 45, "a/0": 0}),
                    dict(positions={"a": [1, 2]}), dict(downtilt_deg={"a/1": float("nan")}),
                    dict(beams={"a": torch.ones(2)})):
        with pytest.raises(ValueError):
            sweep.solve(**options)
    _same(sweep.solve(), net.coverage())
    reflected = net.prepare("a", max_depth=1, refraction=False)
    with pytest.raises(ValueError, match="max_depth"):
        reflected.solve(positions={"a": [2, 1, 3]})
