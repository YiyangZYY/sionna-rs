"""One-bounce diffuse maps against Lambertian theory and Sionna RT 2.2.1."""

import math

import pytest
import torch
from conftest import gpu, load

import sionna_rs.rt as rt
from sionna_rs.rt.radio_materials.radio_material import itu_coefficients_single_layer_slab


def _scene(device, dtype=torch.float32):
    scene = rt.load_scene(rt.scenes.simple_reflector, device=device, dtype=dtype)
    scene.frequency = 3.5e9
    scene.get("reflector").radio_material = rt.RadioMaterial(
        "dielectric", thickness=.018, relative_permittivity=4., conductivity=.08,
        scattering_coefficient=.7, xpd_coefficient=.25, scattering_pattern="lambertian",
        dtype=dtype, device=device,
    )
    return scene


def _map(scene, **overrides):
    options = dict(
        center=[0., 0., .15], size=[2., 2.], cell_size=[1., 1.],
        max_depth=1, los=False, diffuse_reflection=True, reflection_model="jones",
        specular_reflection=False, refraction=False, samples_per_tx=2048,
    )
    return rt.RadioMapSolver()(scene, **(options | overrides))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_lambertian_oblique_ray_has_exact_solid_angle_and_polarization(device):
    scene = _scene(device, torch.float64)
    scene.tx_array = rt.PlanarArray(1, 1, polarization="VH", device=device)
    # Only ray 3 of 5 hits the square at z=0, with cos(incidence)=1/2.
    # Ray 4 points straight down outside the square's y=0.5 edge.
    scene.set_transmitters([[0., .55, .2]] * 3)
    material = scene.get("reflector").radio_material
    eta = material.complex_relative_permittivity(scene.frequency)
    te, tm, _, _ = itu_coefficients_single_layer_slab(
        eta.real.new_tensor(.5), eta, material.thickness, scene.wavelength,
    )
    # The broad horizontal cell catches each sampled outgoing ray. For
    # Lambertian scattering f_s / |cos(cell incidence)| = 1/pi. The solid
    # angle changes from 4*pi/N at launch to 2*pi after the bounce.
    side = 8192.
    scale = scene.wavelength ** 2 * .7 ** 2 / (2 * math.pi * 5 * side ** 2)
    expected = torch.stack([tm.abs().square(), te.abs().square(),
                            .5 * (tm.abs().square() + te.abs().square())]) * scale
    beams = torch.tensor([[1., 0.], [0., 1.], [.5 + .5j, .5 - .5j]], device=device)
    options = dict(samples_per_tx=5, precoding_vec=beams, size=[side, side], cell_size=[side, side])
    gain = _map(scene, **options).path_gain.flatten()
    torch.testing.assert_close(gain, expected, rtol=1e-5, atol=0.)
    material.scattering_coefficient = .35
    half = _map(scene, **options).path_gain.flatten()
    torch.testing.assert_close(half, gain / 4, rtol=1e-5, atol=0.)
    material.scattering_coefficient = 0.
    assert not _map(scene, **options).path_gain.any()


def _panel_scene(device, data):
    scene = _scene(device)
    scene.tx_array = rt.PlanarArray(1, 2, pattern="iso", polarization="VH", device=device)
    scene.set_transmitters(data["positions"], orientations=data["orientations"])
    return scene


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
@torch.no_grad()
def test_diffuse_beam_means_match_sionna_rt(device):
    data = load("rt/diffuse_map.npz")
    assert str(data["version"]) == "2.2.1"
    scene = _panel_scene(device, data)
    reference = torch.from_numpy(data["path_gain"]).double()
    options = dict(
        samples_per_tx=int(data["samples_per_tx"]), precoding_vec=torch.from_numpy(data["weights"]),
    )
    observed = torch.stack([
        _map(scene, **options, seed=int(seed)).path_gain.cpu() for seed in data["seeds"]
    ]).double()
    # Independent RNGs. Bound the difference of means for each TX and cell
    # using the combined Monte Carlo standard error of the two estimates.
    assert (reference.mean(0) > 0).all() and (observed.var(0) > 0).all()
    error = (observed.mean(0) - reference.mean(0)).abs()
    stderr = (reference.var(0) / len(reference) + observed.var(0) / len(observed)).sqrt()
    assert (error < 5 * stderr).all(), error / stderr
    torch.testing.assert_close(observed.mean(0), reference.mean(0), rtol=.07, atol=0.)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_diffuse_seed_is_reproducible_across_site_batches_and_coverage(device):
    data = load("rt/diffuse_map.npz")
    scene = _panel_scene(device, data)
    weights = torch.from_numpy(data["weights"])
    full = _map(scene, seed=17, precoding_vec=weights)
    beams = dict(zip(scene.transmitters, weights, strict=True))
    split = _map(scene, seed=17, precoding_vec=beams, tx_batch_size=2)
    torch.testing.assert_close(split.path_gain, full.path_gain, rtol=1e-5, atol=0.)
    summary = _map(scene, seed=17, precoding_vec=beams, tx_batch_size=1, output="coverage")
    torch.testing.assert_close(summary.rss, full.rss.amax(0), rtol=1e-5, atol=0.)
    torch.testing.assert_close(summary.sinr, full.sinr.amax(0), rtol=1e-5, atol=0.)
    other = _map(scene, seed=18, precoding_vec=weights)
    assert not torch.equal(other.path_gain, full.path_gain)


def test_diffuse_ray_stops_at_next_surface():
    scene = _scene("cpu")
    scene.tx_array = rt.PlanarArray(1, 1)
    scene.set_transmitters([[0., 0., .2]])
    above = dict(center=[0., 0., .4])
    assert _map(scene, **above).path_gain.sum() > 0
    scene.add(rt.SceneObject(
        "screen", vertices=[[-2., -2., .3], [2., -2., .3], [2., 2., .3], [-2., 2., .3]],
        faces=[[0, 1, 2], [2, 3, 0]], radio_material=rt.AbsorberMaterial("absorber"),
    ))
    assert not _map(scene, **above).path_gain.any()


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_mixed_first_order_events_sum_in_power(device):
    scene = _scene(device)
    scene.tx_array = rt.PlanarArray(1, 2, polarization="VH", device=device)
    scene.set_transmitters([[-.06, .04, .2]])
    beam = torch.tensor([1., 1j, -.4j, .25], device=device)

    def gain(**flags):
        return _map(scene, seed=11, precoding_vec=beam, **flags).path_gain

    diffuse = gain()
    specular = gain(diffuse_reflection=False, specular_reflection=True)
    mixed = gain(specular_reflection=True, refraction=True, transmission=True)
    # On the transmitter side, only the two reflection branches contribute.
    assert diffuse.min() > 0 and specular.min() > 0
    torch.testing.assert_close(mixed, specular + diffuse, rtol=1e-5, atol=0.)
    # On the opposite side only the slab transmission branch contributes.
    behind = dict(center=[0., 0., -.15], refraction=True, transmission=True)
    through = gain(**behind, diffuse_reflection=False)
    mixed = gain(**behind, specular_reflection=True)
    assert through.sum() > 0
    torch.testing.assert_close(mixed, through, rtol=1e-5, atol=0.)


def test_diffuse_gradient_scales_with_scattering_and_beam_amplitude():
    scene = _scene("cpu", torch.float64)
    scene.tx_array = rt.PlanarArray(1, 2, polarization="VH")
    scene.set_transmitters([[-.06, .04, .2]], orientations=[[.3, .4, .6]])
    material = scene.get("reflector").radio_material
    amplitude = torch.tensor(.8, dtype=scene.dtype, requires_grad=True)
    weights = amplitude * torch.tensor([1., 1j, -.4j, .25], dtype=torch.complex128)
    gain = _map(scene, precoding_vec=weights).path_gain.sum()
    assert gain > 0
    scattering = material.scattering_coefficient
    # One bounce gives power proportional to S² and to squared beam amplitude.
    ds, da = torch.autograd.grad(gain, (scattering, amplitude))
    torch.testing.assert_close(ds, 2 * gain / scattering, rtol=1e-6, atol=0.)
    torch.testing.assert_close(da, 2 * gain / amplitude, rtol=1e-6, atol=0.)
