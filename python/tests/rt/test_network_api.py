"""Network workflows against Sionna RT 2.2.1 cells and dense RT/SYS results."""

import math

import pytest
import torch
from conftest import gpu, load

import sionna_rs as sn
import sionna_rs.rt as rt
from sionna_rs.sys import simulate_mobility


def _same(left, right):
    assert left.tx_names == right.tx_names
    for field in ("cell_ind", "rss", "interference", "sinr", "cell_centers", "tx_positions"):
        torch.testing.assert_close(getattr(left, field), getattr(right, field), atol=0., rtol=3e-6)


def test_modify_sectors_and_append_csv_without_rebuilding_geometry(tmp_path):
    net = sn.Network.from_scene(rt.scenes.simple_street_canyon, dtype=torch.float64)
    bvh = net.scene.bvh
    net.add_sites([[1., 2., 3.]], names="a", sectors=3, power_dbm=31.)
    a = net.sites["a"]
    assert a.names == ("a/0", "a/1", "a/2")
    a.power_dbm += 3
    a.update(position=[2., 3., 4.], downtilt_deg=12.)
    for i, tx in enumerate(net.sectors.values()):
        assert tx.position.tolist() == [2., 3., 4.]
        assert tx.power_dbm == 34
        assert tx.orientation.rad2deg().tolist() == pytest.approx([i * 120, 12., 0.])
    path = tmp_path / "sites.csv"
    path.write_text("name,x,y,z,power_dbm,azimuth_deg\nb,1,2,5,21,10\n")
    net.load_sites(path)
    assert net.scene.get("b").orientation[0].rad2deg() == pytest.approx(10.)
    a.mute()
    assert a.power_dbm.isneginf().all()
    assert net.scene.bvh is bvh and net.scene.validate() == []
    path.write_text("name,x,y,z,power_dbm\nc,1,2,5,21\na,1,2,3,22\n")
    with pytest.raises(ValueError):
        net.load_sites(path)
    assert "c" not in net.sites and "c" not in net.sectors
    with pytest.raises(ValueError):
        net.add_sites([[1, 1, 1], [2, 2, 2]], names=["c", "c/0"], sectors=2)
    with pytest.raises(ValueError):
        net.add_sites([[1, 1, 1]], names="c", power_dbm=math.nan)
    assert net.scene.get("c") is None


def test_scene_diagnostics():
    scene = rt.Scene()
    assert scene.validate()
    scene.add(rt.Transmitter("bad", position=[0., 0., 0.], orientation=[90., 0., 0.]))
    issues = scene.validate()
    assert len(issues) == 2 and all("bad" in message for message in issues)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_budget_and_sweep_against_official_map(device, monkeypatch):
    data = load("rt/multi_tx.npz")
    net = sn.Network(device=device, temperature=290., bandwidth=20e6, frequency=3.5e9)
    net.add_sites(data["positions"], names=data["names"].tolist(), power_dbm=data["powers_dbm"])
    options = dict(size=[24., 16.], cell_size=[4., 4.], memory_budget="8KiB")
    plan = net.estimate(**options)
    assert plan.num_cells == 24 and plan.num_tx == 3 and plan.full_gain_bytes == 3 * 24 * 4
    assert plan.estimated_bytes <= 8192 and plan.cell_batch_size < 24
    sweep = net.prepare(["west", "north"], **options)
    assert sweep.gain_bytes == 2 * 24 * 4
    before = net.coverage(**options)
    torch.testing.assert_close(before.cell_ind.cpu(), torch.from_numpy(data["association"]))
    torch.testing.assert_close(before.rss.cpu(), torch.from_numpy(data["strongest"]), atol=0., rtol=.05)
    with net.scene.temporary_transmitters(["west", "north"], powers_dbm=[-math.inf, 36.]):
        after = net.coverage(**options)
    net.sites["east"].update(position=[1, 2, 8], power_dbm=1.)
    monkeypatch.setattr(rt.RadioMapSolver, "__call__", lambda *a, **k: pytest.fail("retraced"))
    _same(sweep.solve({"west": -math.inf, "north": 36.}), after)
    _same(sweep.solve(), before)
    with pytest.raises(ValueError, match="fixed"):
        sweep.solve({"east": 30})
    with pytest.raises(ValueError, match="memory_budget"):
        net.prepare("west", size=[100., 100.], memory_budget=100)


def test_sweep_global_order_weak_interference_and_muting():
    net = rt.Network()
    net.add_sites([[0., 0., 10.]] * 3, names=["a", "b", "c"], power_dbm=[30., 30., -90.])
    sweep = net.prepare("a", cell_batch_size=2)
    assert (sweep.solve().cell_ind == 0).all()
    muted = sweep.solve({"a": -math.inf})
    assert (muted.cell_ind == 1).all() and (muted.interference > 0.).all()
    all_sites = net.prepare(list(net.sites))
    assert (all_sites.solve(dict.fromkeys(net.sites, -math.inf)).cell_ind == -1).all()
    with pytest.raises(ValueError):
        net.coverage(size=[40., 40.], memory_budget="1GiB", max_depth=1)
    with pytest.raises(ValueError):
        net.estimate(size=[40., 40.], memory_budget="4KiB", tx_batch_size=3, cell_batch_size=16)


def test_mixed_named_arrays_and_sector_sweep():
    net = rt.Network()
    net.add_sites([[0, 0, 10], [10, 0, 10]], names=["a", "b"], sectors=2,
                  arrays=[rt.PlanarArray(1, 2), rt.PlanarArray(1, 1)])
    weights = {k: torch.ones(t.array.num_ant) for k, t in net.sectors.items()}
    sweep = net.prepare("b", precoding_vec=weights)
    with net.scene.temporary_transmitters(["b/0", "b/1"], powers_dbm=30.):
        _same(sweep.solve({"b": 30.}), net.coverage(precoding_vec=weights))
    with pytest.raises(ValueError):
        sweep.solve({"b": 30., "b/0": 20.})


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
@pytest.mark.parametrize("batch", [1, 3])
def test_streaming_tracks_match_dense_global_handover_and_load(device, batch):
    net = sn.Network(device=device)
    single = rt.PlanarArray(1, 1, device=device)
    net.add_sites([[-5., 0., 5.], [5., 0., 5.], [0., 3., 5.]],
                  arrays=[single, rt.PlanarArray(1, 2, device=device), single])
    tracks = torch.zeros(6, 5, 3, device=device)
    tracks[:, :, 0] = torch.tensor([-5., 3., 4., 4., 0., -5.], device=device)[:, None]
    powers = torch.tensor([[30., 30., -80.]] * 6)
    powers[3] = -math.inf
    powers[4] = -100.
    opts = dict(hysteresis_db=2., trigger_steps=2, min_rss_dbm=-90.,
                demand_bps=torch.tensor([[0., 1e5, 1e8, 2e8, 3e8]] * 6))
    rss = rt.trajectory_rss(net.scene, tracks, powers_dbm=powers)
    expected = simulate_mobility(rss, noise_power_w=net.scene.thermal_noise_power,
                                 bandwidth_hz=net.scene.bandwidth, **opts)
    actual = net.simulate(tracks, powers_dbm=powers, tx_batch_size=batch, point_batch_size=2, **opts)
    assert actual.serving[:, 0].tolist() == [0, 0, 1, -1, -1, 0]
    for field in vars(expected):
        torch.testing.assert_close(getattr(actual, field), getattr(expected, field), rtol=2e-6, atol=0.)


def test_reflected_sweep_slices_rectangular_beams_in_original_order():
    net = rt.Network.from_scene(rt.scenes.simple_reflector)
    net.add_sites([[-3., 0., 3.], [2., 0., 2.], [4., 0., 3.]], arrays=rt.PlanarArray(1, 2))
    real = torch.tensor([[0., 1.], [1., 0.], [1., .5]])
    imag = torch.tensor([[.5, 0.], [0., .2], [0., 0.]])
    options = dict(precoding_vec=(real, imag), samples_per_tx=1024, max_depth=1, refraction=False)
    sweep = net.prepare(["site2", "site0"], **options)
    assert sweep.editable == ("site0", "site2")
    with net.scene.temporary_transmitters("site0", powers_dbm=33.):
        _same(sweep.solve({"site0": 33.}), net.coverage(**options))
