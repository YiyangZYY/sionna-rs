"""Time-batched direct links against the Sionna-style dense RSS and SYS policy."""

import weakref

import pytest
import torch
from conftest import gpu

import sionna_rs.rt as rt
from sionna_rs.rt.network import mobility
from sionna_rs.sys import MobilityResult, simulate_mobility


def _network(device="cpu"):
    net = rt.Network(device=device)
    net.add_sites([[0., 0., 5.]] * 3, power_dbm=[30., 20., 10.])
    return net


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
@pytest.mark.parametrize("size", [1, 2, 4, 9, 12])
def test_chunked_handover_and_load_match_dense_reference(size, device):
    net = _network(device)
    # Switch at 2 and 4 after two consecutive wins. Reattach at 6 and
    # immediately reselect at 7 when the incumbent is muted.
    powers = torch.tensor([
        [30., 0., 0.], [30., 34., 0.], [30., 34., 0.],
        [0., 30., 34.], [0., 30., 34.], [-torch.inf] * 3,
        [0., 30., 0.], [0., -torch.inf, 30.], [-100.] * 3,
    ], dtype=torch.float64)
    tracks = torch.zeros(len(powers), 3, 3, dtype=torch.float64)
    tracks[:, :, 0] = torch.arange(len(tracks))[:, None]
    demand = torch.tensor([[1e4, 0., 1e9]] * len(tracks))
    demand[2:5] = demand[2:5].roll(1, 1)
    options = dict(hysteresis_db=3., trigger_steps=2, min_rss_dbm=-90., demand_bps=demand)
    links = rt.trajectory_rss(net.scene, tracks, powers_dbm=powers)
    expected = simulate_mobility(links, noise_power_w=net.scene.thermal_noise_power,
                                 bandwidth_hz=net.scene.bandwidth, **options)
    assert expected.serving[:, 0].tolist() == [0, 0, 1, 1, 2, -1, 1, 2, -1]
    assert expected.handover[:, 0].nonzero().flatten().tolist() == [2, 4, 7]
    start = 0
    for block in net.iter_simulate(tracks, powers_dbm=powers, chunk_size=size,
                                   tx_batch_size=2, point_batch_size=2, **options):
        stop = min(start + size, len(tracks))
        assert isinstance(block, MobilityResult)
        for field, values in vars(block).items():
            torch.testing.assert_close(values, getattr(expected, field)[start:stop],
                                       rtol=2e-6, atol=0.)
        start = stop
    assert start == len(tracks)


@pytest.mark.parametrize("powers", [None, [10., 20., 30.]])
def test_default_chunks_and_static_power(powers):
    net = _network()
    tracks = torch.zeros(129, 1, 3, requires_grad=True)
    blocks = list(net.iter_simulate(tracks, powers_dbm=powers))
    assert [len(b.serving) for b in blocks] == [128, 1]
    assert torch.is_grad_enabled()
    full = net.simulate(tracks, powers_dbm=powers)
    for field, values in vars(full).items():
        assert not values.requires_grad
        torch.testing.assert_close(torch.cat([getattr(b, field) for b in blocks]), values)


def test_long_tracks_release_results_and_convert_only_requested_steps(monkeypatch):
    # Expanded CPU views simulate a long input without allocating its storage.
    steps = 1_000_000
    tracks = torch.zeros(1, 2, 3, dtype=torch.float64).expand(steps, -1, -1)
    powers = torch.full((1, 3), 30., dtype=torch.float64).expand(steps, -1)
    demand = torch.ones(1, 2, dtype=torch.float64).expand(steps, -1)
    converted = []
    real, watts, traffic = mobility._real, mobility._powers, mobility._demand

    def check_points(scene, value, name):
        assert len(value) == 3
        return real(scene, value, name)

    def check_watts(scene, value, length, count):
        assert length == len(value) == 3
        converted.append(length)
        return watts(scene, value, length, count)

    def check_demand(samples, values):
        assert len(values) == 3
        return traffic(samples, values)

    monkeypatch.setattr(mobility, "_real", check_points)
    monkeypatch.setattr(mobility, "_powers", check_watts)
    monkeypatch.setattr(mobility, "_demand", check_demand)
    blocks = _network().iter_simulate(tracks, powers_dbm=powers, demand_bps=demand, chunk_size=3)
    assert not converted
    first = next(blocks)
    old = [weakref.ref(t) for t in vars(first).values()]
    del first
    next(blocks)
    assert torch.is_grad_enabled()
    assert all(ref() is None for ref in old)
    blocks.close()
    assert converted == [3, 3]


@pytest.mark.parametrize("size", [0, -1, True, 2.5, None])
def test_invalid_chunk_size(size):
    with pytest.raises(ValueError, match="chunk_size"):
        _network().iter_simulate(torch.zeros(2, 1, 3), chunk_size=size)


@pytest.mark.parametrize("key", ["positions", "powers_dbm", "demand_bps"])
def test_nonfinite_inputs_fail_on_affected_block(key):
    inputs = dict(positions=torch.zeros(3, 1, 3), powers_dbm=torch.zeros(3, 3),
                  demand_bps=torch.zeros(3, 1))
    inputs[key][-1] = torch.nan
    blocks = _network().iter_simulate(**inputs, chunk_size=2)
    assert len(next(blocks).serving) == 2
    with pytest.raises(ValueError, match=key):
        next(blocks)
