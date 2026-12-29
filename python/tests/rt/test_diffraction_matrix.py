"""Wedge UTD matrices against Sionna RT 2.2.1 RadioMaterial.eval."""

import math

import pytest
import torch
from conftest import gpu

import sionna_rs.rt as rt
from sionna_rs.rt.radio_materials.diffraction import diffraction_matrix
from sionna_rs.rt.utils.geometry import rotation_matrix


def _rays(device="cpu", dtype=torch.float32):
    # Wedges include a right angle, an open sheet, and oblique edges. Take
    # both branches of the exterior-angle test and both signs of k dot edge.
    def values(items):
        return torch.tensor(items, dtype=dtype, device=device)

    exterior = math.pi * values([1.5, 1.5, 1.25, 1.75, 1.42, 2.])
    phi_prime = values([.6, 2.2, 1.2, 2.6, .91, 1.15])
    phi = values([3.6, 1.2, 3.3, 4.6, 2.8, 4.85])
    axial = values([.1, -.5, .72, -.12, -.28, .45])
    rotation = rotation_matrix(values([
        [0., 0., 0.], [0., 0., 0.], [.3, .4, .2],
        [-.4, .6, .1], [1., .2, -.7], [0., 0., 0.],
    ]))
    tangent, negative_edge, n0 = rotation.unbind(-1)
    edge = -negative_edge
    nn = exterior.sin()[:, None] * tangent - exterior.cos()[:, None] * n0
    transverse = (1 - axial.square()).sqrt()[:, None]

    def radial(angle):
        return angle.cos()[:, None] * tangent + angle.sin()[:, None] * n0

    k_i = axial[:, None] * edge - transverse * radial(phi_prime)
    k_o = axial[:, None] * edge + transverse * radial(phi)
    s_prime = values([1., 4., 1.5, .4, 2., 3.])
    s = values([2., 3., .5, 1.4, 1., 1.25])
    return k_i, k_o, n0, nn, edge, s_prime, s


def _sionna_matrix(properties, rays):
    ref = pytest.importorskip("sionna.rt")
    mi = pytest.importorskip("mitsuba")
    dr = pytest.importorskip("drjit")
    from sionna.rt.constants import InteractionType
    from sionna.rt.utils import spectrum_to_matrix_4f

    def vector(t):
        return mi.Vector3f(*t.T.contiguous().numpy())

    k_i, k_o, n0, nn, edge, s_prime, s = rays
    si = dr.zeros(mi.SurfaceInteraction3f, len(k_i))
    si.n = vector(n0)
    si.sh_frame = mi.Frame3f(si.n)
    si.wi = si.to_local(vector(k_i))
    si.dn_du = si.to_local(vector(edge))
    si.dn_dv = si.to_local(vector(nn))
    kind = InteractionType.DIFFRACTION
    si.dp_du = mi.Vector3f(s.numpy(), s_prime.numpy(), dr.reinterpret_array(mi.Float, mi.UInt(kind)))
    ctx = mi.BSDFContext()
    ctx.component = kind
    result = ref.RadioMaterial("slab", **properties).eval(ctx, si, vector(k_o))
    return torch.from_numpy(spectrum_to_matrix_4f(result).numpy()).movedim(-1, 0)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
@pytest.mark.parametrize("roughness", [0., .7])
def test_diffraction_matches_sionna_rt(device, roughness):
    properties = dict(
        thickness=.018, relative_permittivity=4., conductivity=.08, scattering_coefficient=roughness,
    )
    expected = _sionna_matrix(properties, _rays())
    material = rt.RadioMaterial("slab", **properties, device=device)
    rays = [vector.to(device) for vector in _rays()]
    actual = diffraction_matrix(material, *rays, frequency=3.5e9)
    assert actual.shape == (6, 4, 4)
    torch.testing.assert_close(actual.cpu(), expected, rtol=2e-4, atol=2e-6)


def test_shadow_boundary_parallel_rays_and_absorber():
    material = rt.RadioMaterial("slab", relative_permittivity=4., conductivity=.08)
    rays = _rays()
    k_i, k_o, n0, _, edge, _, _ = rays
    # Forward shadow boundary, reflection boundary and edge-parallel incidence.
    k_o[0] = k_i[0]
    k_o[1] = k_i[1] - 2 * k_i[1].dot(n0[1]) * n0[1]
    k_i[2] = edge[2]
    result = diffraction_matrix(material, *rays, 3.5e9)
    assert result.isfinite().all()
    assert result[:2].abs().amax((1, 2)).min() > 0
    assert not result[2].any()
    assert not diffraction_matrix(rt.AbsorberMaterial("black"), *rays, 3.5e9).any()


def test_diffraction_material_and_range_gradients():
    material = rt.RadioMaterial("slab", relative_permittivity=4., conductivity=.08, dtype=torch.float64)
    *directions, source, target = _rays(dtype=torch.float64)
    thickness_mm = torch.tensor(18., dtype=torch.float64, requires_grad=True)
    source.requires_grad_()

    def evaluate(d, s_prime):
        material.thickness = d * 1e-3
        return diffraction_matrix(material, *directions, s_prime, target, 3.5e9)

    gradients = torch.autograd.grad(evaluate(thickness_mm, source).square().sum(), (thickness_mm, source))
    assert all(g.abs().max() > 0 for g in gradients)
    assert torch.autograd.gradcheck(evaluate, (thickness_mm, source), fast_mode=True)
