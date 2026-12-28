"""Mobile association against Sionna RT 2.2.1 maps and explicit user histories."""

import pytest
import torch
from conftest import gpu, load
from scipy.constants import Boltzmann

import sionna_rs.rt as rt
from sionna_rs.sys import simulate_mobility


def _run(rss, **options):
    return simulate_mobility(rss, noise_power_w=1., bandwidth_hz=100., **options)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_tracks_through_official_cells(device):
    # Each column is one user moving along rows of the reference map.
    data = load("rt/multi_tx.npz")
    rss = torch.from_numpy(data["rss"]).movedim(0, -1).to(device)
    result = simulate_mobility(rss, noise_power_w=290 * Boltzmann * 20e6, bandwidth_hz=20e6)
    torch.testing.assert_close(result.serving.cpu(), torch.from_numpy(data["association"]).long())
    torch.testing.assert_close(result.rss.cpu(), torch.from_numpy(data["strongest"]))
    torch.testing.assert_close(result.sinr.cpu(), torch.from_numpy(data["sinr"]).amax(0),
                               rtol=1e-5, atol=0.)
    assert (result.user_count.sum(1) == rss.shape[1]).all()
    torch.testing.assert_close(result.load, (result.user_count > 0).float())


def test_challenger_streak_restarts_and_outages_do_not_count_as_switches():
    rss = torch.tensor([
        [1., 1., 0.], [1., 3., 0.], [1., 0., 4.], [1., 0., 1.8],
        [1., 0., 4.], [1., 0., 4.], [4., 0., 4.], [1., .02, .01],
        [.01, 0., 0.], [0., 1., 1.],
    ])[:, None]
    # A 20 dBm floor is 0.1 W. With a 3 dB margin a ratio of 1.8 is insufficient.
    result = _run(rss, trigger_steps=2, hysteresis_db=3., min_rss_dbm=20.)
    assert result.serving[:, 0].tolist() == [0, 0, 0, 0, 0, 2, 2, 0, -1, 1]
    assert result.handover[:, 0].nonzero().flatten().tolist() == [5, 7]
    assert result.sinr[1, 0] == .25  # Delayed switch, strongest signal interferes.
    assert result.rss[8, 0] == result.rate_bps[8, 0] == 0.
    assert result.interference[8, 0] == .01
    assert not result.user_count[8].any()


def test_changing_load_and_rate_caps_leave_unused_airtime_idle():
    rss = torch.tensor([[[1., 0.], [1., 0.], [0., 1.]], [[1., 0.], [0., 1.], [0., 0.]]])
    demand = torch.tensor([[10., 100., 0.], [200., 25., 100.]])
    result = _run(rss, demand_bps=demand)
    assert result.user_count.tolist() == [[2, 1], [1, 1]]
    torch.testing.assert_close(result.load, torch.tensor([[.6, 0.], [1., .25]]))
    torch.testing.assert_close(result.rate_bps, torch.tensor([[10., 50., 0.], [100., 25., 0.]]))
    assert result.handover.tolist() == [[False, False, False], [False, True, False]]


def test_weak_interference_and_rate_gradient():
    weak = torch.tensor([[[1e10, .01, .02]]])
    assert _run(weak).interference.item() == pytest.approx(.03)
    rss = torch.tensor([[[3., 1.], [2., .2]], [[2., .8], [.2, 2.]]],
                       dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda x: _run(x).rate_bps, (rss,))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_dynamic_network_from_direct_and_polarized_grid_samples(device):
    scene = rt.load_scene(rt.scenes.simple_reflector, device=device)
    scene.tx_array = rt.PlanarArray(1, 1, polarization="VH", device=device)
    scene.set_transmitters([[-.75, 0., 1.], [.75, 0., 1.]], powers_dbm=30.)
    bvh = scene.bvh
    weights = torch.tensor([1., .25j])
    grid = rt.RadioMapSolver()(
        scene, center=[0., 0., .5], size=[2., 1.], cell_size=[.5, 1.], precoding_vec=weights,
        max_depth=1, reflection_model="jones", refraction=False, samples_per_tx=4096,
    )
    tracks = torch.cat([grid.cell_centers[0, :, None], grid.cell_centers[0].flip(0)[:, None]], 1)
    powers = torch.full((4, 2), 30.)
    powers[-1, 1] = -torch.inf
    for source, options in ((scene, {"precoding_vec": weights}), (grid, {})):
        links = rt.trajectory_rss(source, tracks, powers_dbm=powers, **options)
        result = simulate_mobility(links, noise_power_w=source.thermal_noise_power,
                                   bandwidth_hz=scene.bandwidth)
        assert result.serving.tolist() == [[0, 1], [0, 1], [1, 0], [0, 0]]
        assert result.user_count[-1].tolist() == [2, 0]
        assert scene.bvh is bvh and scene.get("tx1").power_dbm == 30.


@pytest.mark.parametrize("bad", [dict(hysteresis_db=-1), dict(trigger_steps=True),
                                  dict(trigger_steps=0), dict(min_rss_dbm=torch.nan),
                                  dict(demand_bps=torch.zeros(2, 1)), dict(demand_bps=torch.tensor([[-1.]]))])
def test_invalid_policy(bad):
    with pytest.raises(ValueError):
        _run(torch.ones(1, 1, 1), **bad)


def test_invalid_physical_inputs():
    for value in [torch.zeros(0, 1, 1), torch.ones(2, 3), torch.tensor([[[-1.]]]),
                  torch.tensor([[[torch.inf]]])]:
        with pytest.raises(ValueError, match="rss"):
            _run(value)
    with pytest.raises(ValueError, match="noise_power_w"):
        simulate_mobility(torch.ones(1, 1, 1), noise_power_w=0., bandwidth_hz=1.)
