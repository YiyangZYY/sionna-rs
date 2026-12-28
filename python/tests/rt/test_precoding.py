"""Radio-map transmit beams, following Sionna RT 2.2.1 RadioMapSolver."""

import math

import pytest
import torch
from conftest import gpu

import sionna_rs.rt as rt


def _scene(module=rt, *, device="cpu"):
    scene = module.load_scene(device=device) if module is rt else module.load_scene()
    scene.frequency = 3.5e9
    scene.tx_array = module.PlanarArray(num_rows=1, num_cols=2, pattern="iso", polarization="V")
    for i in range(2):
        scene.add(module.Transmitter(f"tx{i}", position=[0.0, 0.0, 5 * math.sqrt(3)]))
    return scene


def _map(scene, weights, module=rt):
    # Distance 10 m, departure direction y-component 0.5. With half-wavelength
    # spacing, the second element leads the first by pi/2.
    return module.RadioMapSolver()(
        scene, center=[0.0, 5.0, 0.0], orientation=[0.0, 0.0, 0.0],
        size=[1.0, 1.0], cell_size=[1.0, 1.0], max_depth=0,
        precoding_vec=weights, samples_per_tx=100_000,
    )


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_each_transmitter_steers_its_own_beam(device):
    scene = _scene(device=device)
    weights = torch.tensor([[1, -1j], [1, 1j]], device=device) / math.sqrt(2)
    friis = (scene.wavelength / (4 * math.pi * 10)) ** 2
    gain = _map(scene, weights).path_gain.flatten() / friis
    torch.testing.assert_close(gain.cpu(), torch.tensor([2., 0.]), atol=1e-6, rtol=1e-6)
    split = _map(scene, (weights.real, weights.imag))
    torch.testing.assert_close(split.path_gain.flatten() / friis, gain)


def test_shared_beam_rotates_with_transmitter():
    scene = _scene()
    scene.transmitters["tx1"].orientation = [math.pi / 2, 0.0, 0.0]
    # Unnormalized weights. The second transmitter sees the cell broadside.
    gain = _map(scene, torch.ones(2)).path_gain.flatten()
    friis = (scene.wavelength / (4 * math.pi * 10)) ** 2
    torch.testing.assert_close(gain / friis, torch.tensor([2., 4.]))


def test_polarization_major_ports_and_orthogonal_fields():
    scene = _scene()
    scene.tx_array = rt.PlanarArray(num_rows=1, num_cols=2, polarization="VH")
    # TX0 excites both V ports coherently. TX1 excites orthogonal V/H ports.
    weights = torch.tensor([[1, -1j, 0, 0], [1, 0, -1, 0]])
    gain = _map(scene, weights).path_gain.flatten()
    friis = (scene.wavelength / (4 * math.pi * 10)) ** 2
    torch.testing.assert_close(gain / friis, torch.tensor([4., 2.]))


def test_real_and_complex_gradients_match_finite_differences():
    scene = rt.Scene(dtype=torch.float64)
    scene.tx_array = rt.PlanarArray(num_rows=1, num_cols=2, pattern="tr38901")
    tx = rt.Transmitter("tx", position=[-3., 0., 1.], dtype=torch.float64)
    scene.add(tx)
    weights = torch.tensor([0.8 - 0.3j, 0.1j], dtype=torch.complex128, requires_grad=True)
    angles = torch.tensor([0.2, -0.1, 0.4], dtype=torch.float64, requires_grad=True)

    def gain(w, orientation):
        tx.orientation = orientation
        return _map(scene, w).path_gain * 1e6

    assert torch.autograd.gradcheck(gain, (weights, angles))


def test_mesh_uses_the_same_array_factor():
    scene = rt.load_scene(rt.scenes.simple_reflector)
    scene.tx_array = rt.PlanarArray(num_rows=1, num_cols=2)
    scene.add(rt.Transmitter("tx", position=[0., 0., 10.]))
    surface = next(iter(scene.objects.values()))
    result = rt.RadioMapSolver()(scene, measurement_surface=surface, max_depth=0,
                                 precoding_vec=torch.ones(2))
    diff = result.cell_centers - result.tx_positions[0]
    dist = torch.linalg.norm(diff, dim=-1)
    factor = 2 + 2 * torch.cos(math.pi * diff[:, 1] / dist)
    friis = (scene.wavelength / (4 * math.pi * dist)) ** 2
    torch.testing.assert_close(result.path_gain[0] / friis, factor)


@pytest.mark.parametrize("weights, error", [
    (torch.ones(3), ValueError),
    (torch.ones(1, 2), ValueError),
    (torch.ones(2, 2, 1), ValueError),
    (torch.tensor([1., torch.inf]), ValueError),
    ((torch.ones(2), torch.ones(1)), ValueError),
    ((torch.ones(2), torch.ones(2, dtype=torch.complex64)), TypeError),
    (torch.ones(2, dtype=torch.int64), TypeError),
])
def test_invalid_precoding(weights, error):
    with pytest.raises(error, match="precoding_vec"):
        _map(_scene(), weights)


@pytest.mark.parametrize("options", [dict(max_depth=1), dict(max_depth=0, los=False)])
def test_rejects_non_los_precoding(options):
    with pytest.raises(NotImplementedError, match="precoding_vec"):
        rt.RadioMapSolver()(_scene(), precoding_vec=torch.ones(2), **options)


def test_per_tx_beams_match_sionna_rt():
    ref = pytest.importorskip("sionna.rt")
    mi = pytest.importorskip("mitsuba")
    weights = torch.tensor([[1., -1j], [1., 0.]])
    weights[0] /= math.sqrt(2)
    reference_weights = tuple(mi.TensorXf(t.contiguous().numpy()) for t in (weights.real, weights.imag))
    oracle = _map(_scene(ref), reference_weights, ref)
    actual = _map(_scene(), weights).path_gain
    # The oracle integrates rays over the cell, while we evaluate the center.
    torch.testing.assert_close(actual, torch.from_numpy(oracle.path_gain.numpy()), rtol=0.05, atol=0)
