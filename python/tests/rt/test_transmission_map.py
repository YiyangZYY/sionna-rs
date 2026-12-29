"""Thin-slab transmission maps against Sionna RT 2.2.1 and ITU-R P.2040."""

import math

import pytest
import torch
from conftest import gpu, load

import sionna_rs.rt as rt
from sionna_rs.rt.radio_materials.radio_material import itu_coefficients_single_layer_slab
from sionna_rs.rt.utils.fibonacci import fibonacci_lattice


def _scene(device="cpu", *, layers=1):
    scene = rt.Scene(device=device, dtype=torch.float64)
    scene.frequency = 3.5e9
    material = rt.RadioMaterial(
        "dielectric", thickness=.018, relative_permittivity=4., conductivity=.08,
        dtype=scene.dtype, device=device,
    )
    for i in range(layers):
        z = -.2 * i
        scene.add(rt.SceneObject(
            f"sheet{i}", vertices=[[-4., -4., z], [4., -4., z], [4., 4., z], [-4., 4., z]],
            faces=[[0, 1, 2], [2, 3, 0]], radio_material=material,
            device=device, dtype=scene.dtype,
        ))
    scene.tx_array = rt.PlanarArray(1, 1, polarization="VH", device=device)
    scene.set_transmitters([[0., 0., .3]] * 2)
    return scene


def _options(**overrides):
    # Only ray 3 of 5 crosses this .2 m cell after travelling 1.2 m.
    ray = fibonacci_lattice(5, dtype=torch.float64)[3]
    options = dict(
        center=[1.2 * ray[0].item(), 1.2 * ray[1].item(), -.3],
        size=[.2, .2], cell_size=[.2, .2], samples_per_tx=5, max_depth=1,
        specular_reflection=False, refraction=True, transmission=True, los=False,
        precoding_vec=torch.eye(2),
    )
    return options | overrides


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
@pytest.mark.parametrize("layers", [1, 2])
def test_oblique_sheets_preserve_te_and_tm_and_respect_depth(device, layers):
    scene = _scene(device, layers=layers)
    slab = scene.get("sheet0").radio_material
    eta = slab.complex_relative_permittivity(scene.frequency)
    _, _, te, tm = itu_coefficients_single_layer_slab(
        eta.real.new_tensor(.5), eta, slab.thickness, scene.wavelength,
    )
    # The vertical port excites TM and the horizontal port excites TE.
    # The measurement plane has cos(incidence) = .5.
    coefficient = scene.wavelength ** 2 / (4 * math.pi * 5 * .2 ** 2 * .5)
    expected = torch.stack([tm, te]).abs().pow(2 * layers) * coefficient
    solver = rt.RadioMapSolver()
    options = _options(max_depth=layers)
    full = solver(scene, **options)
    torch.testing.assert_close(full.path_gain.flatten(), expected, rtol=1e-5, atol=0.)
    summary = solver(scene, **options, tx_batch_size=1, output="coverage")
    torch.testing.assert_close(summary.rss, full.rss.amax(0), rtol=1e-5, atol=0.)
    torch.testing.assert_close(summary.sinr, full.sinr.amax(0), rtol=1e-5, atol=0.)
    if layers == 2:
        assert not solver(scene, **_options(max_depth=1)).path_gain.any()


def test_lossless_quarter_wave_at_normal_incidence():
    scene = _scene()
    # Only ray 4 reaches this cell. A lossless n=2 slab one quarter of
    # an internal wavelength thick transmits [2n/(1+n²)]² in power.
    scene.get("sheet0").radio_material = rt.RadioMaterial(
        "quarter_wave", thickness=scene.wavelength / 8, relative_permittivity=4.,
        conductivity=0., dtype=scene.dtype,
    )
    options = _options(center=[0., 0., -.3], los=True)
    gain = rt.RadioMapSolver()(scene, **options).path_gain
    expected = .64 * scene.wavelength ** 2 / (4 * math.pi * 5 * .2 ** 2)
    torch.testing.assert_close(gain, torch.full_like(gain, expected), rtol=1e-5, atol=0.)


def test_absorber_and_unblocked_cells():
    scene = _scene()
    scene.get("sheet0").radio_material = rt.AbsorberMaterial("absorber", dtype=scene.dtype)
    solver = rt.RadioMapSolver()
    assert not solver(scene, **_options(los=True)).path_gain.any()
    front = _options(center=[.1, .2, .1], precoding_vec=None)
    assert not solver(scene, **front).path_gain.any()
    front["los"] = True
    actual = solver(scene, **front).path_gain
    assert actual.min() > 0
    direct = solver(scene, **(front | dict(max_depth=0, transmission=False))).path_gain
    torch.testing.assert_close(actual, direct, rtol=1e-6, atol=0.)


def test_slab_and_beam_gradients():
    scene = _scene()
    material = scene.get("sheet0").radio_material
    thickness_mm = torch.tensor(18., dtype=scene.dtype, requires_grad=True)
    beam = torch.tensor([.9, .2j], dtype=torch.complex128, requires_grad=True)

    def gain(d, weights):
        material.thickness = d * 1e-3
        return rt.RadioMapSolver()(scene, **_options(precoding_vec=weights)).path_gain.sum() * 1e3

    gradients = torch.autograd.grad(gain(thickness_mm, beam), (thickness_mm, beam))
    assert all(g.abs().max() > 0 for g in gradients)
    assert torch.autograd.gradcheck(gain, (thickness_mm, beam))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_transmission_matches_sionna_rt(device):
    data = load("rt/transmission.npz")
    assert str(data["version"]) == "2.2.1"
    scene = rt.load_scene(rt.scenes.simple_reflector, device=device)
    scene.frequency = 3.5e9
    next(iter(scene.objects.values())).radio_material = rt.RadioMaterial(
        "dielectric", thickness=.018, relative_permittivity=4., conductivity=.08, device=device,
    )
    scene.tx_array = rt.PlanarArray(1, 2, pattern="iso", polarization="VH", device=device)
    scene.add(rt.Transmitter("tx", position=[-.4, 0., .3], orientation=[.3, .4, .6], device=device))
    actual = rt.RadioMapSolver()(
        scene, center=[.4, 0., -.3], size=[.4, .4], cell_size=[.2, .2], orientation=[0., 0., 0.],
        samples_per_tx=32_768, max_depth=1, los=False, specular_reflection=False,
        refraction=True, transmission=True,
    )
    expected = torch.from_numpy(data["path_gain"])
    assert expected.min() > 0.
    torch.testing.assert_close(actual.path_gain.cpu(), expected, rtol=2e-4, atol=0.)


@pytest.mark.parametrize("options, error, match", [
    (dict(transmission="yes"), TypeError, "transmission"),
    (dict(refraction=False), ValueError, "refraction=True"),
    (dict(specular_reflection=True), ValueError, "specular_reflection=False"),
    (dict(diffuse_reflection=True), NotImplementedError, "diffuse_reflection"),
    (dict(samples_per_tx=0), ValueError, "samples_per_tx"),
    (dict(max_depth=0), ValueError, "max_depth"),
    (dict(measurement_surface=object()), NotImplementedError, "Mesh"),
    (dict(transmission=False, precoding_vec=None), NotImplementedError, "transmission=True"),
])
def test_transmission_rejects_unsupported_modes(options, error, match):
    with pytest.raises(error, match=match):
        rt.RadioMapSolver()(_scene(), **_options(**options))
