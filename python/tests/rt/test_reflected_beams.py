"""Specular transmit beams against array theory and Sionna RT 2.2.1."""

import math

import pytest
import torch
from conftest import gpu

import sionna_rs.rt as rt


def _scene(device="cpu", *, dtype=torch.float32, count=1):
    scene = rt.load_scene(rt.scenes.simple_reflector, dtype=dtype, device=device)
    scene.tx_array = rt.PlanarArray(num_rows=2, num_cols=1, vertical_spacing=0.25)
    for i in range(count):
        scene.add(rt.Transmitter(f"tx{i}", position=[0., 0., 1.], device=device, dtype=dtype))
    return scene


def _reflected(scene, weights, samples=5, **kwargs):
    return rt.RadioMapSolver()(
        scene, center=[0., 0., 0.5], size=[0.5, 0.5], cell_size=[0.5, 0.5],
        max_depth=1, refraction=False, los=False, samples_per_tx=samples,
        precoding_vec=weights, **kwargs,
    ).path_gain.flatten()


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
@torch.no_grad()
def test_single_reflected_ray_uses_departure_not_arrival(device):
    # Of five midpoint rays only i=2 hits the cell after reflecting off z=0.
    # Its vertical component reverses on reflection, swapping the two beams.
    scene = _scene(device, count=3)
    weights = torch.tensor([[1, -1j], [1, 1j], [math.sqrt(2), 0]]) / math.sqrt(2)
    gain = _reflected(scene, weights)
    assert gain[2] > 0
    dz = math.sin(2 * 2.3999631)
    delta = math.sin(2 * math.pi * 0.25 * dz)
    expected = torch.tensor([1 - delta, 1 + delta, 1.])
    torch.testing.assert_close(gain.cpu() / gain[2].cpu(), expected, rtol=1e-5, atol=1e-6)
    batched = _reflected(scene, weights, tx_batch_size=2)
    torch.testing.assert_close(batched, gain, rtol=1e-5, atol=1e-14)

    # Rolling TX0 rotates the vertical array into y. This ray has zero y.
    scene.transmitters["tx0"].orientation = [0., 0., math.pi / 2]
    rolled = _reflected(scene, weights)
    torch.testing.assert_close(rolled[0], gain[2], rtol=1e-5, atol=0)


@torch.no_grad()
def test_default_reflected_beam_and_unsupported_models():
    scene = _scene()
    with pytest.raises(NotImplementedError, match="refraction=False"):
        rt.RadioMapSolver()(scene, max_depth=1)
    uniform = torch.full((2,), 2 ** -0.5)
    torch.testing.assert_close(_reflected(scene, None), _reflected(scene, uniform), rtol=1e-5, atol=0.)
    scene.tx_array = rt.PlanarArray(1, 1, polarization="VH")
    with pytest.raises(NotImplementedError, match="single-polarized"):
        _reflected(scene, None)
    assert _reflected(scene, "element").item() > 0.


@torch.no_grad()
def test_element_pattern_and_explicit_unit_weight_share_launch_direction():
    scene = _scene()
    scene.tx_array = rt.PlanarArray(num_rows=1, num_cols=1)
    iso = _reflected(scene, None)
    scene.tx_array = rt.PlanarArray(num_rows=1, num_cols=1, pattern="dipole")
    dipole = _reflected(scene, None)
    expected = 1.5 * math.cos(2 * 2.3999631) ** 2
    assert (dipole / iso).item() == pytest.approx(expected, rel=1e-4)
    torch.testing.assert_close(_reflected(scene, torch.ones(1)), dipole, rtol=1e-5, atol=0)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_reflected_weight_and_rotation_gradients(device):
    scene = _scene(device, dtype=torch.float64)
    weights = torch.tensor([1 + .2j, .3j], dtype=torch.complex128, device=device, requires_grad=True)
    angles = torch.tensor([0., .35, .1], dtype=torch.float64, device=device, requires_grad=True)

    def solve(w, orientation):
        scene.transmitters["tx0"].orientation = orientation
        return _reflected(scene, w) * 1e4

    with pytest.warns(UserWarning, match="no gradients"):
        power = solve(weights, angles)
        grads = torch.autograd.grad(power.sum(), (weights, angles))
        assert all(g.abs().max() > 0 for g in grads)
        assert torch.autograd.gradcheck(solve, (weights, angles))


@torch.no_grad()
def test_reflected_beams_match_sionna_rt_on_metal():
    ref = pytest.importorskip("sionna.rt")
    mi = pytest.importorskip("mitsuba")
    oracle = ref.load_scene(ref.scene.simple_reflector)
    oracle.tx_array = ref.PlanarArray(
        num_rows=2, num_cols=1, vertical_spacing=0.25, pattern="iso", polarization="V",
    )
    for i in range(2):
        oracle.add(ref.Transmitter(f"tx{i}", position=[0., 0., 1.]))
    w = torch.tensor([[1., -1j], [math.sqrt(2), 0.]]) / math.sqrt(2)
    split = tuple(mi.TensorXf(x.contiguous().numpy()) for x in (w.real, w.imag))
    ref_map = ref.RadioMapSolver()(
        oracle, center=[0., 0., 0.5], orientation=[0., 0., 0.], size=[0.5, 0.5],
        cell_size=[0.5, 0.5], max_depth=1, refraction=False, los=False,
        samples_per_tx=100_000, precoding_vec=split,
    )
    actual = _reflected(_scene(count=2), w, samples=100_000)
    expected = torch.from_numpy(ref_map.path_gain.numpy()).flatten()
    # Distinct lattices sample the cell. The scalar slab approximation is
    # close to the angle-dependent field in this near-normal metal geometry.
    torch.testing.assert_close(actual, expected, rtol=0.05, atol=0)
    torch.testing.assert_close(actual[0] / actual[1], expected[0] / expected[1], rtol=1e-3, atol=0)
