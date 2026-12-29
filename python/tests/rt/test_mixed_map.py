"""Planar Jones branches against two-slab theory and Sionna RT 2.2.1."""

import math

import pytest
import torch
from conftest import gpu, load

import sionna_rs.rt as rt


def _scene(device, height, *, dtype=torch.float32):
    scene = rt.Scene(device=device, dtype=dtype, frequency=3.5e9)
    material = rt.RadioMaterial(
        "dielectric", thickness=.018, relative_permittivity=4., conductivity=.08,
        dtype=dtype, device=device,
    )
    for i, z in enumerate((0., .6)):
        scene.add(rt.SceneObject(
            f"sheet{i}", vertices=[[-4., -4., z], [4., -4., z], [4., 4., z], [-4., 4., z]],
            faces=[[0, 1, 2], [2, 3, 0]], radio_material=material, dtype=dtype, device=device,
        ))
    scene.tx_array = rt.PlanarArray(1, 1, polarization="VH", dtype=dtype, device=device)
    scene.set_transmitters([[0., 0., height]])
    return scene


def _map(scene, height, **changes):
    options = dict(center=[0., 0., height], size=[.2, .2], cell_size=[.2, .2], samples_per_tx=5,
                   max_depth=2, specular_reflection=True, refraction=True,
                   transmission=True, reflection_model="jones", los=False)
    return rt.RadioMapSolver()(scene, **(options | changes))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
@pytest.mark.parametrize("tx_z, plane_z", [(.3, .9), (.9, .15)])
def test_both_event_orders_and_energy_at_normal_incidence(device, tx_z, plane_z):
    scene = _scene(device, tx_z, dtype=torch.float64)
    slab = scene.get("sheet0").radio_material
    slab.thickness = scene.wavelength / 8
    slab.conductivity = 0.
    # Normal incidence on a lossless n=2 quarter-wave slab gives T=.64
    # and R=.36. Only axial rays reach this small cell. At depth two
    # the new path is RT from the gap or TR from above the top sheet.
    scale = scene.wavelength ** 2 / (4 * math.pi * 5 * .2 ** 2)
    one = _map(scene, plane_z, max_depth=1).path_gain.item()
    two = _map(scene, plane_z).path_gain.item()
    assert one / scale == pytest.approx(.64, rel=1e-5)
    assert (two - one) / scale == pytest.approx(.64 * .36, rel=1e-5)
    if tx_z < plane_z:
        three = _map(scene, plane_z, max_depth=3).path_gain.item()
        assert (three - two) / scale == pytest.approx(.64 * .36 ** 2, rel=1e-5)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_split_branches_agree_with_sionna_sampling(device):
    data = load("rt/mixed_map.npz")
    assert str(data["version"]) == "2.2.1"
    for i, (tx_z, plane_z) in enumerate(((.3, .9), (.9, .15))):
        scene = _scene(device, tx_z)
        grid = _map(scene, plane_z, size=[2., 2.], cell_size=[1., 1.],
                    samples_per_tx=int(data["samples_per_tx"]))
        # The official solver samples a single event per ray, while ours
        # integrates all enabled events over the launch lattice.
        reference = torch.from_numpy(data["path_gain"][i]).double()
        expected = reference.mean(0)
        observed = grid.path_gain.cpu().double()
        assert (expected > 0).all()
        torch.testing.assert_close(observed, expected, atol=0., rtol=.03)
        assert ((observed - expected).abs() < 5 * reference.std(0) / math.sqrt(len(reference))).all()


def test_beam_and_slab_gradients_survive_mixed_paths():
    scene = _scene("cpu", .3, dtype=torch.float64)
    slab = scene.get("sheet0").radio_material
    thickness = torch.tensor(18., dtype=scene.dtype, requires_grad=True)
    beam = torch.tensor([.9, .2j], dtype=torch.complex128, requires_grad=True)

    def mixed(mm, weights):
        slab.thickness = mm * 1e-3
        return 1e3 * (_map(scene, .9, precoding_vec=weights).path_gain
                      - _map(scene, .9, precoding_vec=weights, max_depth=1).path_gain)

    grads = torch.autograd.grad(mixed(thickness, beam).sum(), (thickness, beam))
    assert all(g.abs().max() > 0. for g in grads)
    assert torch.autograd.gradcheck(mixed, (thickness, beam))


def test_transparent_sheet_preserves_a_diffuse_round_trip():
    # A single axial ray travels from z=.9 through the upper sheet at .6,
    # scatters at z=0 and transmits through the upper sheet on the way back.
    scene = _scene("cpu", .9, dtype=torch.float64)
    scene.remove("sheet1")
    scene.get("sheet0").radio_material.scattering_coefficient = 1.
    options = dict(diffuse_reflection=True, specular_reflection=False,
                   size=[8192., 8192.], cell_size=[8192., 8192.], samples_per_tx=2)
    bare = _map(scene, .8, **options, transmission=False, refraction=False, max_depth=1)
    assert bare.path_gain.item() > 0.
    side = 4096.
    scene.add(rt.SceneObject(
        "window", vertices=[[-side, -side, .6], [side, -side, .6],
                            [side, side, .6], [-side, side, .6]],
        faces=[[0, 1, 2], [2, 3, 0]], dtype=scene.dtype,
        radio_material=rt.RadioMaterial("air", relative_permittivity=1.,
                                        conductivity=0., thickness=.01, dtype=scene.dtype),
    ))
    assert not _map(scene, .8, **options, max_depth=2).path_gain.any()
    through = _map(scene, .8, **options, max_depth=3)
    torch.testing.assert_close(through.path_gain, bare.path_gain, rtol=1e-5, atol=0.)
