"""Planar Jones maps against Sionna RT 2.2.1, two-bounce theory and finite differences."""

import math

import pytest
import torch
from conftest import gpu, load

import sionna_rs.rt as rt
from sionna_rs.rt.radio_materials.radio_material import itu_coefficients_single_layer_slab
from sionna_rs.rt.utils.fibonacci import fibonacci_lattice


def _slab(scene):
    return rt.RadioMaterial(
        "dielectric", thickness=.018, relative_permittivity=4., conductivity=.08,
        dtype=scene.dtype, device=scene.device,
    )


def _map(scene, weights, samples, **kwargs):
    return rt.RadioMapSolver()(
        scene, center=[.4, 0., .3], size=[.4, .4], cell_size=[.2, .2], samples_per_tx=samples,
        max_depth=1, los=False, refraction=False, reflection_model="jones",
        precoding_vec=weights, **kwargs,
    )


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_oblique_beams_match_sionna_and_streaming(device):
    data = load("rt/polarized_specular.npz")
    scene = rt.load_scene(rt.scenes.simple_reflector, device=device)
    scene.frequency = 3.5e9
    scene.get("reflector").radio_material = _slab(scene)
    scene.tx_array = rt.PlanarArray(1, 2, polarization="VH", device=device)
    scene.set_transmitters(data["positions"], orientations=data["orientations"])
    weights = torch.from_numpy(data["weights"])
    samples = int(data["samples_per_tx"])
    full = _map(scene, weights, samples)
    torch.testing.assert_close(full.path_gain.cpu(), torch.from_numpy(data["path_gain"]),
                               rtol=2e-4, atol=0.)
    beams = dict(zip(scene.transmitters, weights, strict=True))
    summary = _map(scene, beams, samples, tx_batch_size=2, output="coverage")
    torch.testing.assert_close(summary.rss, full.rss.amax(0), rtol=1e-5, atol=0.)
    torch.testing.assert_close(summary.sinr, full.sinr.amax(0), rtol=1e-5, atol=0.)


def test_two_bounces_keep_te_and_tm_distinct_and_average_unweighted_fields():
    scene = rt.Scene(dtype=torch.float64)
    slab = _slab(scene)
    for name, z in (("floor", 0.), ("ceiling", .6)):
        scene.add(rt.SceneObject(
            name, vertices=[[-4., -4., z], [4., -4., z], [4., 4., z], [-4., 4., z]],
            faces=[[0, 1, 2], [2, 3, 0]], radio_material=slab,
        ))
    scene.tx_array = rt.PlanarArray(1, 1, polarization="VH")
    scene.set_transmitters([[0., 0., .3]] * 2)
    # Only ray 3 crosses this cell after reflecting at z = 0 and z = 0.6.
    # It travels (0.3 + 0.6 + 0.35) / cos(60 degrees) metres.
    ray = fibonacci_lattice(5, dtype=scene.dtype)[3]
    center = [2.5 * ray[0], 2.5 * ray[1], .25]

    def run(depth, beams):
        return rt.RadioMapSolver()(
            scene, center=center, size=[.2, .2], cell_size=[.2, .2], samples_per_tx=5,
            max_depth=depth, los=False, refraction=False, reflection_model="jones",
            precoding_vec=beams,
        ).path_gain.flatten()

    assert not run(1, torch.eye(2)).any()
    eta = slab.complex_relative_permittivity(scene.frequency)
    te, tm, _, _ = itu_coefficients_single_layer_slab(
        -ray[2], eta, slab.thickness, scene.wavelength,
    )
    coefficient = scene.wavelength ** 2 / (4 * math.pi * 5 * .2 ** 2 * .5)
    expected = torch.stack([tm, te]).abs().pow(4) * coefficient
    torch.testing.assert_close(run(2, torch.eye(2)), expected, rtol=1e-5, atol=0.)
    torch.testing.assert_close(run(2, "element"), expected.mean().expand(2), rtol=1e-5, atol=0.)
    uniform = torch.full((2,), 2 ** -0.5, dtype=scene.dtype)
    torch.testing.assert_close(run(2, None), run(2, uniform), rtol=1e-5, atol=0.)


def test_jones_beam_orientation_and_material_gradients():
    scene = rt.load_scene(rt.scenes.simple_reflector, dtype=torch.float64)
    slab = _slab(scene)
    scene.get("reflector").radio_material = slab
    scene.tx_array = rt.PlanarArray(1, 2, polarization="VH")
    scene.set_transmitters([[-.4, 0., .3]])
    weights = torch.tensor([1., .4j, .6, -.3j], dtype=torch.complex128, requires_grad=True)
    angles = torch.tensor([.2, -.1, .45], dtype=scene.dtype, requires_grad=True)
    log_susceptibility = torch.tensor(math.log(3.), dtype=scene.dtype, requires_grad=True)

    def solve(beam, orientation, log_chi):
        scene.get("tx0").orientation = orientation
        slab.relative_permittivity = 1 + log_chi.exp()
        return _map(scene, beam, 1024).path_gain.sum() * 1e4

    inputs = weights, angles, log_susceptibility
    gradients = torch.autograd.grad(solve(*inputs), inputs)
    assert all(g.abs().max() > 0 for g in gradients)
    assert torch.autograd.gradcheck(solve, inputs)


def test_jones_requires_explicit_specular_transport():
    scene = rt.Scene()
    with pytest.raises(ValueError, match="reflection_model"):
        rt.RadioMapSolver()(scene, reflection_model="invalid")
    with pytest.raises(NotImplementedError, match="refraction=False"):
        rt.RadioMapSolver()(scene, reflection_model="jones")
