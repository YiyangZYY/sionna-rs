"""Check joint transport against single-TX Sionna RT-style Jones solves."""

import pytest
import torch
from conftest import gpu

import sionna_rs.rt as rt


def _case(device, dtype=torch.float32):
    scene = rt.Scene(device=device, dtype=dtype)
    for i, z in enumerate((0., .8)):
        slab = rt.RadioMaterial(
            f"wall{i}", relative_permittivity=3. + i, thickness=.016 + i * .002,
            conductivity=.05, scattering_coefficient=.35 + .2 * i,
            xpd_coefficient=.2, dtype=dtype, device=device,
        )
        scene.add(rt.SceneObject(
            f"sheet{i}", vertices=[[-2., -2., z], [2., -2., z], [2., 2., z], [-2., 2., z]],
            faces=[[0, 1, 2], [2, 3, 0]], radio_material=slab, dtype=dtype, device=device,
        ))
    scene.tx_array = rt.PlanarArray(1, 2, pattern="tr38901", polarization="VH",
                                    dtype=dtype, device=device)
    # The middle TX misses both sheets. Rays launched above the upper
    # sheet can transmit into the gap before their second interaction.
    scene.set_transmitters(
        [[-.37, .16, .24], [10000., 10000., .5], [.8, -.5, 1.21], [-.4, .7, .6]],
        orientations=[[.2, .1, -.2], [.4, -.2, .1], [-.3, .4, .1], [.7, -.3, .6]],
        powers_dbm=[30., 31., 25., 18.],
    )
    weights = torch.tensor([
        [1., .5j, .2, .1j], [.1j, .9, .5, .3], [.8, -.4j, .2j, .3], [.5j, .3, -.6, .7j],
    ], device=device, dtype=torch.complex128 if dtype == torch.float64 else torch.complex64)
    return scene, weights


def _solve(scene, weights, batch, **overrides):
    options = dict(
        center=[.1, -.05, .45], orientation=[.1, .25, .03], size=[4., 4.], cell_size=[.8, .8],
        max_depth=2, samples_per_tx=257, seed=813, los=False, reflection_model="jones",
        specular_reflection=True, transmission=True, refraction=True, diffuse_reflection=True,
        precoding_vec=weights, tx_batch_size=batch,
    )
    return rt.RadioMapSolver()(scene, **(options | overrides))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
@torch.no_grad()
def test_mixed_batch_reduces_traversals_and_preserves_per_site_random_streams(device, monkeypatch):
    scene, weights = _case(device)
    trace = scene.trace_closest
    launches = []

    def counted(origins, *args, **kwargs):
        launches.append(origins.numel() // 3)
        return trace(origins, *args, **kwargs)

    monkeypatch.setattr(scene, "trace_closest", counted)
    reference = _solve(scene, weights, 1)
    serial_calls, serial_rays = len(launches), sum(launches)
    launches.clear()
    joint = _solve(scene, weights, 4)
    assert len(launches) < serial_calls
    assert sum(launches) == serial_rays
    assert max(launches) > 257
    assert not reference.path_gain[1].any()
    assert (reference.path_gain[[0, 2, 3]].sum((1, 2)) > 0).all()
    torch.testing.assert_close(joint.path_gain, reference.path_gain, rtol=3e-5, atol=0.)
    coverage = _solve(scene, weights, 4, output="coverage")
    torch.testing.assert_close(coverage.cell_ind, reference.cell_ind)
    torch.testing.assert_close(coverage.rss, reference.rss.amax(0), rtol=3e-5, atol=0.)
    torch.testing.assert_close(coverage.sinr, reference.sinr.amax(0), rtol=5e-5, atol=0.)
    different_seed = _solve(scene, weights, 4, seed=814)
    assert not torch.allclose(joint.path_gain, different_seed.path_gain, rtol=1e-3, atol=0.)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
@torch.no_grad()
def test_changed_tx_retraced_alone_matches_new_batch(device):
    scene, weights = _case(device)
    first = _solve(scene, weights, 4)
    scene.update_transmitters("tx2", positions=[.4, .6, .5], orientations=[.8, -.1, .2])
    weights[2] = weights[2].roll(1)
    updated = _solve(scene, weights, 4)
    keep = [0, 1, 3]
    torch.testing.assert_close(first.path_gain[keep], updated.path_gain[keep], rtol=3e-5, atol=0.)
    assert not torch.allclose(first.path_gain[2], updated.path_gain[2], rtol=1e-3, atol=0.)
    tx = scene.get("tx2")
    with scene.temporary_transmitters("tx2", positions=tx.position[None],
                                      orientations=tx.orientation, replace=True):
        solo = _solve(scene, weights[2], 1)
    torch.testing.assert_close(solo.path_gain[0], updated.path_gain[2], rtol=3e-5, atol=0.)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_mixed_gradients_match_serial_beams_angles_and_materials(device):
    scene, weights = _case(device, torch.float64)
    angles = torch.stack([tx.orientation for tx in scene.transmitters.values()]).detach()
    plates = [scene.get(f"sheet{i}").radio_material for i in range(2)]

    def gradients(batch):
        beam = weights.clone().requires_grad_()
        orientation = angles.clone().requires_grad_()
        scene.update_transmitters(orientations=orientation)
        result = _solve(scene, beam, batch, samples_per_tx=113)
        # Unequal coefficients expose a gradient assigned to the wrong TX.
        scale = beam.real.new_tensor([1., 2., 3., 4.])
        loss = result.path_gain.sum((1, 2)) @ scale
        parameters = (beam, orientation, plates[0].thickness, plates[1].scattering_coefficient)
        return torch.autograd.grad(loss, parameters)

    serial = gradients(1)
    joint = gradients(4)
    for actual, expected in zip(joint, serial, strict=True):
        assert torch.isfinite(expected).all() and expected.abs().max() > 0
        torch.testing.assert_close(actual, expected, rtol=1e-7, atol=1e-14)
    assert not joint[0][1].any() and not joint[1][1].any()


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
@pytest.mark.parametrize("specular,diffuse", [(True, False), (False, True), (True, True)])
def test_joint_slab_inference_matches_material_methods(device, specular, diffuse, monkeypatch):
    from sionna_rs.rt.radio_map_solvers import slab_transport

    scene, weights = _case(device)
    options = dict(specular_reflection=specular, diffuse_reflection=diffuse)
    expected = _solve(scene, weights, 4, **options).path_gain.detach()
    original = slab_transport.itu_coefficients_single_layer_slab
    calls = []

    def count(*args):
        calls.append(len(args[0]))
        return original(*args)

    monkeypatch.setattr(slab_transport, "itu_coefficients_single_layer_slab", count)
    with torch.no_grad():
        actual = _solve(scene, weights, 4, **options).path_gain
    # One initial hit and at most one more hit per outgoing branch.
    assert 0 < len(calls) <= 2 + int(specular) + int(diffuse)
    torch.testing.assert_close(actual, expected, rtol=3e-5, atol=1e-16)
