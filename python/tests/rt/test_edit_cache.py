"""Incremental edits against uncached Sionna RT-style gain layers."""

import pytest
import torch
from conftest import gpu

import sionna_rs.rt as rt


GRID = dict(center=[0., 0., .5], size=[4., 4.], cell_size=[1., 1.], cell_batch_size=7)


def _network(device="cpu"):
    net = rt.Network.from_scene(rt.scenes.simple_reflector, device=device)
    panel = rt.PlanarArray(1, 2, pattern="tr38901", device=device)
    net.add_sites([[-1., 0., 1.], [1., 0., 1.], [0., 1., 1.]], arrays=panel,
                  names=["a", "b", "c"], power_dbm=30.)
    return net


def _same(actual, expected):
    for field in ("cell_ind", "rss", "interference", "sinr", "tx_positions"):
        torch.testing.assert_close(getattr(actual, field), getattr(expected, field),
                                   rtol=1e-5, atol=0.)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
@pytest.mark.parametrize("depth", [0, 2])
def test_hits_across_power_changes_and_partial_edits(device, depth, monkeypatch):
    net = _network(device)
    options = GRID | dict(max_depth=depth, refraction=False, reflection_model="jones",
                          samples_per_tx=256, diffuse_reflection=bool(depth))
    if depth:
        net.scene.get("reflector").radio_material.scattering_coefficient = .5
    sweep = net.prepare(["a", "c"], **options)
    control = net.prepare(["a", "c"], edit_cache_bytes=0, **options)
    original = sweep.solve()
    pos = torch.tensor([-.6, .1, 1.1], device=device)
    beam = torch.tensor([.5, .6j], device=device)
    azimuth = torch.tensor(32., device=device)
    tilt = torch.tensor(6., device=device)
    edits = dict(positions={"a": pos}, beams={"c": beam},
                 azimuth_deg={"a": azimuth}, downtilt_deg={"a": tilt})
    expected = control.solve({"a": 23.}, **edits)
    assert control.edit_cache_bytes == 0
    rays = []
    original_trace = rt.Scene.trace_occluded

    def trace(scene, origins, *args, **kwargs):
        rays.append(len(origins))
        return original_trace(scene, origins, *args, **kwargs)

    monkeypatch.setattr(rt.Scene, "trace_occluded", trace)
    first = sweep.solve(**edits)
    assert sum(rays) == 32
    assert sweep.edit_cache_bytes == sweep.gain_bytes
    rays.clear()
    first.rss.zero_()
    first.tx_positions.zero_()
    _same(sweep.solve({"a": 23.}, **edits), expected)
    _same(sweep.solve(), original)
    assert not rays

    # A single mutated input invalidates only the affected sector.
    for value in (beam, pos, azimuth, tilt):
        value.add_(.1)
        rays.clear()
        actual = sweep.solve(**edits)
        assert sum(rays) == 16
        _same(actual, control.solve(**edits))
    with pytest.raises(ValueError, match="shape"):
        sweep.solve(beams={"c": beam[None]})
    net.scene.bvh["tri_v0"].zero_()
    with pytest.raises(RuntimeError, match="BVH"):
        sweep.solve(**edits)


def test_lru_eviction_and_clear_preserve_snapshot(monkeypatch):
    net = _network()
    sweep = net.prepare("a", edit_cache_bytes=128, **GRID)
    assert sweep.gain_bytes == 64 and sweep.edit_cache_bytes == 0
    rays = []
    original_trace = rt.Scene.trace_occluded

    def trace(scene, origins, *args, **kwargs):
        rays.append(len(origins))
        return original_trace(scene, origins, *args, **kwargs)

    monkeypatch.setattr(rt.Scene, "trace_occluded", trace)
    for yaw, misses in [(20, 1), (30, 2), (20, 2), (40, 3), (20, 3), (30, 4)]:
        sweep.solve(azimuth_deg={"a": yaw})
        assert sum(rays) == misses * 16
        assert sweep.edit_cache_bytes == min(misses, 2) * 64
    sweep.clear_edit_cache()
    assert sweep.edit_cache_bytes == 0
    sweep.solve(azimuth_deg={"a": 30.})
    assert sum(rays) == 5 * 16
    _same(sweep.solve(), net.coverage(**GRID))


def test_tie_break_and_power_reduction_across_cache_and_background():
    net = rt.Network()
    net.add_sites([[0., 0., 2.]] * 3, names=["a", "b", "c"], power_dbm=30.)
    sweep = net.prepare(["a", "c"], **GRID)
    edits = dict(positions={"a": [0., 0., 2.], "c": [0., 0., 2.]})
    sweep.solve(positions={"c": [0., 0., 2.]})
    expected = net.coverage(**GRID)
    for _ in range(3):
        _same(sweep.solve(**edits), expected)
    muted = sweep.solve({"a": -torch.inf}, **edits)
    assert (muted.cell_ind == 1).all()
    torch.testing.assert_close(muted.interference, muted.rss)
    _same(sweep.solve(**edits), expected)


def test_edit_storage_respects_explicit_memory_budget_and_small_limits():
    from sionna_rs.rt.radio_map_solvers.budget import estimate_coverage

    net = _network()
    plan = estimate_coverage(net.scene, size=GRID["size"], cell_size=GRID["cell_size"],
                             cached_tx=1, cell_batch_size=7, tx_batch_size=1)
    for options in (dict(memory_budget=plan.estimated_bytes), dict(edit_cache_bytes=63)):
        sweep = net.prepare("a", tx_batch_size=1, **GRID, **options)
        sweep.solve(azimuth_deg={"a": 15.})
        assert sweep.edit_cache_bytes == 0
    for value in (-1, 1.5, True):
        with pytest.raises(ValueError, match="edit_cache_bytes"):
            net.prepare("a", edit_cache_bytes=value)


def test_interrupted_tile_does_not_publish_partial_layer(monkeypatch):
    from sionna_rs.rt.network import retrace

    net = _network()
    sweep = net.prepare("a", **GRID)
    original = retrace._los_tiles

    def interrupted(*args, **kwargs):
        yield next(original(*args, **kwargs))
        raise RuntimeError("interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(retrace, "_los_tiles", interrupted)
        with pytest.raises(RuntimeError, match="interrupted"):
            sweep.solve(positions={"a": [-1., .1, 1.]})
    assert sweep.edit_cache_bytes == 0
    net.sites["a"].update(position=[-1., .1, 1.])
    _same(sweep.solve(positions={"a": [-1., .1, 1.]}), net.coverage(**GRID))
