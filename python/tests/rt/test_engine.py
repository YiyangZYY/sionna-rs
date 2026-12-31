"""Resident LoS frames against Sionna RT 2.2.1 vectors and ordinary coverage."""

import pytest
import torch
from conftest import gpu, load

import sionna_rs.rt as rt


GRID = dict(size=[24., 16.], cell_size=[4., 4.], center=[0., 0., 1.5])


def _scene(device):
    scene = rt.load_scene(rt.scenes.simple_street_canyon, device=device)
    scene.tx_array = rt.PlanarArray(1, 2, device=device)
    scene.set_transmitters([[-8., 0., 6.], [8., 0., 6.], [-8., 0., 6.]],
                           arrays=[None, rt.PlanarArray(1, 1, device=device), None],
                           powers_dbm=[30., 29., 30.], orientations=[.1, -.2, 0.])
    return scene


def _same(actual, expected):
    assert actual.tx_names == expected.tx_names
    assert actual.thermal_noise_power == expected.thermal_noise_power
    for name in ("cell_ind", "tx_positions", "rss", "interference", "sinr", "cell_centers", "cell_vectors"):
        a, b = getattr(actual, name), getattr(expected, name)
        assert not a.requires_grad
        torch.testing.assert_close(a.cpu(), b.cpu(), rtol=2e-5, atol=1e-14)


def test_sionna_cells_and_snapshot():
    data = load("rt/multi_tx.npz")
    scene = rt.Scene(temperature=290., bandwidth=20e6, frequency=3.5e9)
    scene.tx_array = rt.PlanarArray(1, 1)
    scene.set_transmitters(data["positions"], names=data["names"].tolist(), powers_dbm=data["powers_dbm"])
    expected = rt.Network(scene).coverage(**GRID)
    with rt.Engine(scene, **GRID, memory_budget="8KiB") as engine:
        scene.frequency *= 2
        scene.set_transmitters([[1., 0., 3.]])
        result = engine.solve()
        torch.testing.assert_close(result.cell_ind, torch.from_numpy(data["association"]))
        torch.testing.assert_close(result.rss, torch.from_numpy(data["strongest"]), atol=0., rtol=.05)
        result.cell_centers.zero_()
        result.tx_positions.zero_()
        result.rss.zero_()
        _same(engine.solve(), expected)
    engine.close()
    with pytest.raises(RuntimeError, match="closed"):
        engine.solve()


@pytest.mark.parametrize("device,capture", [("cpu", False), pytest.param("cuda", False, marks=gpu),
                                            pytest.param("cuda", True, marks=gpu)])
def test_moving_transmitters_keep_previous_results(device, capture):
    scene = _scene(device)
    beams = {"tx1": torch.ones(1), "tx0": torch.tensor([1., 1j]), "tx2": torch.tensor([1., 1j])}
    opts = dict(**GRID, precoding_vec=beams, tx_batch_size=1, cell_batch_size=7)
    base = torch.stack([tx.position for tx in scene.transmitters.values()])
    frames = torch.stack([base, base + 2., base - 1.]).requires_grad_()
    powers = torch.tensor([[30., 29., 30.], [20., 40., 10.], [-torch.inf] * 3])
    net = rt.Network(scene)
    expected = []
    for pos, power in zip(frames, powers, strict=True):
        with scene.temporary_transmitters(positions=pos, powers_dbm=power):
            expected.append(net.coverage(**opts))
    with rt.Engine(scene, **opts, cuda_graph=capture) as engine:
        saved = list(engine.simulate(frames, powers_dbm=powers))
        assert len(saved) == 3
        _same(engine.solve(frames[1], powers_dbm=powers[1]), expected[1])
        beams["tx0"].zero_()
        scene.tx_array.normalized_positions.zero_()
        scene.bvh["tri_v0"].zero_()
        _same(engine.solve(), expected[0])
    for actual, ref in zip(saved, expected, strict=True):
        _same(actual, ref)
    assert (saved[-1].cell_ind == -1).all()


def test_engine_rejects_invalid_requests_and_recovers():
    scene = _scene("cpu")
    for devices in ([], [0, 0], [-1], [True], "gpu"):
        with pytest.raises(ValueError, match="devices"):
            rt.Engine(scene, **GRID, devices=devices)
    with pytest.raises(RuntimeError, match="process group"):
        rt.Engine(scene, **GRID, distributed=True)
    with pytest.raises(ValueError, match="memory_budget"):
        rt.Engine(scene, **GRID, memory_budget=1)
    for value in (0., 1.01, True, float("nan")):
        with pytest.raises(ValueError, match="gpu_memory_utilization"):
            rt.Engine(scene, **GRID, gpu_memory_utilization=value)
    with pytest.raises(ValueError, match="either"):
        rt.Engine(scene, **GRID, gpu_memory_utilization=.8, memory_budget="1MiB")
    with rt.Engine(scene, **GRID) as engine:
        for pos in (torch.zeros(2, 3), torch.full((3, 3), float("nan"))):
            with pytest.raises(ValueError, match="positions"):
                engine.solve(pos)
        for powers in ([1., 2.], float("inf"), True):
            with pytest.raises(ValueError, match="powers_dbm"):
                engine.solve(powers_dbm=powers)
        with pytest.raises(ValueError, match="frames"):
            list(engine.simulate(torch.zeros(3, 3)))
        assert not list(engine.simulate(torch.empty(0, 3, 3)))
        assert (engine.solve(powers_dbm=-torch.inf).cell_ind == -1).all()
        _same(engine.solve(), rt.Network(scene).coverage(**GRID))


@gpu
def test_singleton_cuda_batch_preserves_precoded_ties():
    scene = _scene("cuda")
    scene.update_transmitters(positions=[1., 2., 5.], powers_dbm=30., arrays=scene.tx_array)
    result = rt.RadioMapSolver()(scene, **GRID, max_depth=0, tx_batch_size=2)
    torch.testing.assert_close(result.rss[0], result.rss[2], rtol=0., atol=0.)
    assert (result.cell_ind[result.rss[0] > 0] == 0).all()


@gpu
def test_multiple_gpus_with_cpu_scene_and_global_ties():
    if torch.cuda.device_count() < 2:
        pytest.skip("needs two CUDA devices")
    scene = _scene("cpu")
    scene.update_transmitters(positions=[1., 2., 5.], powers_dbm=30., arrays=scene.tx_array)
    expected = rt.Network(scene).coverage(**GRID)
    with rt.Engine(scene, **GRID, devices=[1, 0], gpu_memory_utilization=.85) as engine:
        assert engine.estimate.num_tx == 3
        result = engine.solve()
        assert result.rss.device == torch.device("cuda:1")
        _same(result, expected)
