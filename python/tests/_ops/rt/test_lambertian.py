"""Native Lambertian transport against the per-polarization PyTorch reference.

The incident and outgoing spherical bases can differ from the implicit
Jones bases near either pole. Exercise both rotations and the field norms.
"""

import math
from types import SimpleNamespace

import pytest
import torch
from conftest import gpu

from sionna_rs._ops.rt.lambertian import lambertian_field
from sionna_rs.rt.radio_map_solvers.slab_transport import _diffuse


def _inputs(n, polarizations, device):
    generator = torch.Generator().manual_seed(42)

    def unit_vectors():
        v = torch.randn(n, 3, generator=generator)
        return torch.nn.functional.normalize(v, dim=1)

    normals = unit_vectors()
    incident = unit_vectors()
    outgoing = unit_vectors()
    incident[(incident * normals).sum(1) > 0] *= -1
    outgoing[(outgoing * normals).sum(1) < 0] *= -1
    field = torch.randn(n, 4, polarizations, generator=generator)
    reflected = torch.randn(n, 4, polarizations, generator=generator)
    scattering = torch.rand(n, generator=generator)
    kx = torch.linspace(0., 1., n)
    a, b = (1 - kx).sqrt(), kx.sqrt()
    xpd = torch.stack((a, -b, b, a), dim=1).reshape(n, 2, 2)
    return tuple(t.to(device) for t in (incident, outgoing, normals, field, reflected, scattering, xpd))


def _check(args, solid_angle):
    incident, outgoing, normals, field, reflected, scattering, xpd = args
    hit = SimpleNamespace(dirs=incident, normals=normals, field=field, solid_angle=solid_angle)
    expected = _diffuse(hit, outgoing, reflected, scattering, xpd)
    actual = lambertian_field(*args, solid_angle=solid_angle)
    assert actual.shape == field.shape and actual.is_contiguous()
    assert actual.dtype == torch.float32 and actual.device == field.device
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
    return actual


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
@pytest.mark.parametrize("polarizations", [1, 2])
@pytest.mark.parametrize("n", [0, 1, 63, 64, 65, 4099])
def test_lambertian_matches_tensor_reference(device, polarizations, n):
    args = _inputs(n, polarizations, device)
    _check(args, 4 * math.pi / 1024)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_zero_and_independent_polarization_norms(device):
    args = _inputs(71, 2, device)
    _, _, _, field, reflected, scattering, _ = args
    field[0] = 0.
    field[1, :, 0] = 0.
    reflected[2, :, 1] = 0.
    scattering[3] = 0.
    # A shared norm over both polarizations would couple their amplitudes.
    field[4:, :, 0] *= .001
    reflected[4:, :, 1] *= .01
    result = _check(args, 2 * math.pi)
    assert result.isfinite().all()
    assert not result[0].any() and not result[3].any()
    assert not result[1, :, 0].any() and result[1, :, 1].norm() > 0
    assert not result[2, :, 1].any() and result[2, :, 0].norm() > 0


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_poles_polar_caps_and_grazing_direction(device):
    args = _inputs(12, 2, device)
    incident, outgoing, normals, *_ = args
    # Straddle the implicit-basis switch at |z| = 1 - 5e-7 in float32.
    cap = incident.new_tensor([
        [0., 0., 1.], [0., 0., -1.], [1e-7, 0., 1.], [0., -1e-7, -1.],
        [.0004, -.0003, 1.], [-.0003, .0004, -1.], [.0012, .0006, 1.],
        [.0006, -.0012, -1.], [1., 0., 0.], [-1., 0., 0.], [0., 1., 0.], [0., -1., 0.],
    ])
    incident.copy_(torch.nn.functional.normalize(cap, dim=1))
    outgoing.copy_(-incident.roll(2, dims=0))
    normals.copy_(torch.nn.functional.normalize(outgoing - incident, dim=1))
    normals[-1] = normals.new_tensor([0., 0., 1.])
    result = _check(args, 2 * math.pi)
    assert not result[-1].any()


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_lambertian_handles_unaligned_and_strided_inputs(device):
    args = _inputs(129, 2, device)
    unaligned = tuple(t.new_empty(t.numel() + 1)[1:].view_as(t).copy_(t) for t in args)
    _check(unaligned, .1)
    _check(tuple(t[1::2] for t in args), .1)


def test_lambertian_validates_inputs_before_native_launch():
    args = _inputs(5, 2, "cpu")
    assert not _check(args, 0.).any()
    for angle in (-1., math.nan, math.inf):
        with pytest.raises(ValueError, match="solid angle"):
            lambertian_field(*args, solid_angle=angle)
    with pytest.raises(ValueError, match="field shape"):
        lambertian_field(*_inputs(5, 3, "cpu"), solid_angle=.1)
    with pytest.raises(ValueError, match="shape"):
        lambertian_field(*args[:-1], args[-1][0], solid_angle=.1)
    with pytest.raises(TypeError, match="float32"):
        lambertian_field(args[0].double(), *args[1:], solid_angle=.1)


def test_lambertian_fake_output():
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        args = [torch.empty(shape) for shape in (
            (19, 3), (19, 3), (19, 3), (19, 4, 2), (19, 4, 2), (19,), (19, 2, 2),
        )]
        out = lambertian_field(*args, solid_angle=.5)
        assert out.shape == (19, 4, 2) and out.dtype == torch.float32 and out.is_contiguous()


@gpu
def test_lambertian_cuda_graph_replays_changed_inputs():
    inputs = _inputs(129, 2, "cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        expected = _check(inputs, 2 * math.pi)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = lambertian_field(*inputs, solid_angle=2 * math.pi)
    inputs[4].mul_(.5)
    graph.replay()
    torch.testing.assert_close(output, .5 * expected, rtol=2e-5, atol=2e-6)
