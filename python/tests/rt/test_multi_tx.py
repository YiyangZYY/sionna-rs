"""Multi-transmitter maps against Sionna RT 2.2.1 and independent power sums."""

from contextlib import nullcontext

import pytest
import torch
from conftest import gpu, load

import sionna_rs.rt as rt


def _scene(device="cpu", geometry=None, num_cols=1):
    scene = rt.load_scene(geometry, device=device)
    scene.frequency = 3.5e9
    scene.temperature = 290.
    scene.bandwidth = 20e6
    scene.tx_array = rt.PlanarArray(num_rows=1, num_cols=num_cols, pattern="iso", polarization="V")
    data = load("rt/multi_tx.npz")
    for name, xyz, power in zip(data["names"], data["positions"], data["powers_dbm"], strict=True):
        scene.add(rt.Transmitter(str(name), position=xyz, power_dbm=power, device=device))
    return scene


def _solve(scene, *, max_depth=0, **kwargs):
    return rt.RadioMapSolver()(
        scene, center=[0., 0., 1.5], size=[24., 16.], cell_size=[4., 4.],
        max_depth=max_depth, **kwargs,
    )


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_multi_tx_matches_sionna_and_preserves_global_interference(device):
    scene = _scene(device)
    data = load("rt/multi_tx.npz")
    full = _solve(scene)
    for size in (1, 2, 5):
        m = _solve(scene, tx_batch_size=size)
        assert m.num_tx == 3 and m.tx_names == ("west", "east", "north")
        for key in ("path_gain", "rss", "sinr"):
            actual = getattr(m, key)
            torch.testing.assert_close(actual, getattr(full, key), atol=0, rtol=1e-6)
            # The reference integrates over finite cells by sampling rays.
            # Our LoS map evaluates Friis at each exact cell center.
            torch.testing.assert_close(actual.cpu(), torch.from_numpy(data[key]), atol=0, rtol=.05)
        torch.testing.assert_close(m.cell_ind.cpu(), torch.from_numpy(data["association"]))
        torch.testing.assert_close(m.transmitter_radio_map("rss").cpu(),
                                   torch.from_numpy(data["strongest"]), atol=0, rtol=.05)
        torch.testing.assert_close(m.transmitter_radio_map("rss", "east"), full.rss[1])
        torch.testing.assert_close(m.transmitter_radio_map("path_gain", 2), full.path_gain[2])
        assert (m.tx_association() != m.cell_ind).any()


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
@pytest.mark.parametrize("refraction", [True, False])
def test_reflected_batches_match_and_bound_occlusion_queries(device, refraction, monkeypatch):
    scene = _scene(device, rt.scenes.simple_reflector)
    options = dict(max_depth=1, samples_per_tx=4097, refraction=refraction)
    with pytest.warns(UserWarning, match="refracted") if refraction else nullcontext():
        full = _solve(scene, **options)
    calls = []
    original = scene.trace_occluded

    def trace(orig, *args, **kwargs):
        calls.append(len(orig))
        return original(orig, *args, **kwargs)

    monkeypatch.setattr(scene, "trace_occluded", trace)
    with pytest.warns(UserWarning, match="refracted") if refraction else nullcontext():
        batched = _solve(scene, tx_batch_size=2, **options)
    assert calls == [48, 24]
    torch.testing.assert_close(batched.path_gain, full.path_gain, rtol=1e-5, atol=0)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_batched_beams_and_gradients(device):
    scene = _scene(device, num_cols=2)
    w = torch.tensor([[1., -1j], [1., 1.], [0.5j, 1j]], requires_grad=True, device=device)

    def evaluate(size):
        m = _solve(scene, tx_batch_size=size, precoding_vec=w)
        return m.rss, torch.autograd.grad(m.sinr.sum(), w)[0]

    eager, grad = evaluate(None)
    batched, grad_b = evaluate(2)
    torch.testing.assert_close(batched, eager, rtol=1e-5, atol=1e-12)
    torch.testing.assert_close(grad_b, grad, rtol=1e-5, atol=1e-5)


def test_snapshot_and_power_sweep():
    scene = _scene()
    m = _solve(scene)
    rss, positions, sinr = m.rss.clone(), m.tx_positions.clone(), m.sinr.clone()
    scene.transmitters["east"].power_dbm = 0.
    scene.transmitters["west"].position = [0., 0., 1.]
    scene.remove("north")
    scene.bandwidth *= 1000
    assert m.tx_names == ("west", "east", "north")
    torch.testing.assert_close(m.tx_positions, positions)
    torch.testing.assert_close(m.rss, rss)
    torch.testing.assert_close(m.sinr, sinr)
    power = torch.tensor(40., requires_grad=True)
    revised = m.with_tx_powers_dbm({"west": power, "east": -torch.inf})
    assert revised.path_gain is m.path_gain
    assert revised.rss[1].count_nonzero() == 0
    torch.testing.assert_close(revised.rss[0], rss[0] * 10, rtol=1e-6, atol=0)
    assert torch.autograd.grad(revised.sinr[0].sum(), power)[0] > 0
    torch.testing.assert_close(m.rss, rss)
    for bad in ({"typo": 30.}, {"west": float("nan")}, {"west": [1., 2.]}):
        with pytest.raises(ValueError):
            m.with_tx_powers_dbm(bad)


def test_near_far_interferer_survives_float32_rounding():
    scene = _scene()
    m = _solve(scene).with_tx_powers_dbm({"west": 115., "east": 20., "north": 20.})
    expected = m.rss[0] / (m.rss[1:].sum(0) + scene.thermal_noise_power)
    torch.testing.assert_close(m.sinr[0], expected, rtol=1e-6, atol=0)


def test_sampling_never_falls_back_to_an_unrelated_cell():
    m = _solve(_scene())
    with pytest.raises(ValueError, match="north"):
        m.sample_positions(3, metric="rss")
    pos, idx, counts = m.sample_positions(3, metric="rss", return_valid_counts=True)
    assert counts.tolist() == [3, 3, 0]
    assert pos[2].isnan().all() and (idx[2] == -1).all()
    for i in range(2):
        assert (m.cell_ind.flatten()[idx[i]] == i).all()
    _, idx = m.sample_positions(3, metric="path_gain")
    for i in range(3):
        assert (m.tx_association().flatten()[idx[i]] == i).all()
    muted = m.with_tx_powers_dbm(dict.fromkeys(m.tx_names, -torch.inf))
    assert (muted.cell_ind == -1).all()


def test_invalid_selections_and_batch_sizes():
    with pytest.raises(NotImplementedError, match="refracted"):
        _solve(_scene(geometry=rt.scenes.simple_reflector), max_depth=1, specular_reflection=False)
    scene = _scene()
    for size in (False, 0, -1, 1.5):
        with pytest.raises(ValueError, match="tx_batch_size"):
            _solve(scene, tx_batch_size=size)
    m = _solve(scene)
    for tx in (True, -1, 3, "missing"):
        with pytest.raises(ValueError):
            m.transmitter_radio_map("rss", tx)
    with pytest.raises(ValueError, match="metric"):
        m.sample_positions(1, metric="typo")
