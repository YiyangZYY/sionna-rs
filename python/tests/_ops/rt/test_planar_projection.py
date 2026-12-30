"""Native per-ray projection against angular_specular's tensor implementation."""

from types import SimpleNamespace

import pytest
import torch
from conftest import gpu

from sionna_rs._ops.rt import radio_map_solvers as ops
from sionna_rs._ops.rt.radio_map_solvers import project_planar_cells
from sionna_rs.rt.radio_map_solvers.angular_specular import _add_cells
from sionna_rs.rt.utils.geometry import rotation_matrix


def _project(origins, dirs, stop, power, sites, *, nx=7, ny=5, num_tx=3, polarized=True):
    return project_planar_cells(
        origins, dirs, stop, power, sites, origins.new_zeros(3),
        torch.eye(3, device=origins.device), origins.new_ones(2),
        num_tx=num_tx, nx=nx, ny=ny, coefficient=.25, polarized=polarized,
    )


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
@pytest.mark.parametrize("polarized", [True, False])
def test_half_open_bounds_incidence_and_occlusion(device, polarized):
    origins = torch.tensor([
        [-1., -1., 1.], [1., 0., 1.], [0., 1., 1.], [0., 0., 1.],
        [0., 0., .001], [0., 0., .5], [0., 0., 1.], [0., 0., 1.],
        [-.75, 0., .0025], [0., 0., 1.], [0., 0., 1.],
    ], device=device)
    dirs = torch.zeros_like(origins)
    dirs[:, 2] = -1.
    dirs[6, 2] = 0.
    dirs[7, 2] = -1e-6
    dirs[8] = dirs.new_tensor([.9999875, 0., -.005])
    stop = torch.full((len(dirs),), torch.inf, device=device)
    stop[3] = 1.
    stop[5] = .4
    sites = torch.tensor([0, 1, 2, 1, 0, 1, 0, 1, 2, -1, 3], device=device)
    indices, contributions = _project(
        origins, dirs, stop, torch.ones_like(stop), sites, nx=2, ny=2, polarized=polarized,
    )
    # Only the lower corner and a grazing ray contribute. All other indices
    # must still be legal for the unconditional scatter that follows.
    assert indices.dtype == torch.int64 and contributions.dtype == torch.float32
    assert ((indices >= 0) & (indices < 12)).all()
    assert indices[0] == 0 and indices[8] == 10
    assert indices[1:8].unique().numel() == 7
    expected = torch.zeros_like(stop)
    expected[0] = .25
    expected[8] = 50. if polarized else 25.
    torch.testing.assert_close(contributions, expected)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
@pytest.mark.parametrize("count", [0, 1, 63, 64, 65, 4099])
def test_rotated_plane_matches_tensor_scatter_for_unaligned_inputs(device, count):
    rng = torch.Generator(device=device).manual_seed(123)
    center = torch.tensor([.25, -.35, 1.5], device=device)
    rotation = rotation_matrix(center)
    size = torch.tensor([.5, .25], device=device)
    rmap = SimpleNamespace(to_world=rotation, center=center, cell_size=size, cells_per_dim=(7, 11))
    origins = torch.randn(count + 1, 3, device=device, generator=rng)[1:]
    directions = torch.randn(3, count, device=device, generator=rng).T
    stop = torch.rand(count + 1, device=device, generator=rng)[1:] * 4.
    power = torch.rand(count + 1, device=device, generator=rng)[1:]
    sites = torch.arange(count + 1, device=device)[1:] % 3
    indices, values = project_planar_cells(
        origins, directions, stop, power, sites, center, rotation, size,
        num_tx=3, nx=11, ny=7, coefficient=.11, polarized=True,
    )
    assert indices.shape == values.shape == (count,)
    expected = center.new_zeros(3, 77)
    hit = SimpleNamespace(points=origins, sites=sites)
    # Force the differentiable PyTorch branch even when CUDA is available.
    with torch.enable_grad():
        _add_cells(rmap, expected, hit, directions, stop, power, .11, True)
    actual = center.new_zeros(3 * 77).scatter_add_(0, indices, values)
    torch.testing.assert_close(actual.view_as(expected), expected, rtol=2e-5, atol=1e-7)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_large_flat_index_and_strided_sites(device):
    origins = torch.tensor([[0., 0., 1.]], device=device).expand(3, -1)
    stop = torch.full((3,), 2., device=device)
    sites = torch.arange(6, device=device)[1::2]
    indices, _ = _project(origins, -origins, stop, stop, sites, nx=65536, ny=65536, num_tx=6)
    torch.testing.assert_close(indices, (sites * 65536 + 32768) * 65536 + 32768)


@gpu
def test_projection_uses_current_cuda_stream():
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        origins = torch.tensor([[0., 0., 1.]], device="cuda").expand(1025, -1)
        stop = torch.full((len(origins),), 2., device="cuda")
        sites = torch.zeros_like(stop, dtype=torch.long)
        indices, values = _project(origins, -origins, stop, stop, sites)
        result = torch.zeros(105, device="cuda").scatter_add_(0, indices, values)
    stream.synchronize()
    assert result[17] == 512.5 and result.sum() == 512.5


def test_projection_validates_buffers_before_passing_pointers():
    origins = torch.zeros(2, 3)
    stop = torch.ones(2)
    with pytest.raises(ValueError, match="shape"):
        _project(torch.tensor(0.), origins, stop, stop, stop.long())
    with pytest.raises(TypeError, match="int64"):
        _project(origins, origins, stop, stop, stop)
    with pytest.raises(ValueError, match="shape"):
        _project(origins, origins[:1], stop, stop, stop.long())
    with pytest.raises(ValueError, match="positive"):
        _project(origins, origins, stop, stop, stop.long(), nx=0)


@gpu
def test_solver_dispatches_only_float32_inference_to_native(monkeypatch):
    calls = []

    def record(*args, **kwargs):
        calls.append(args[0].dtype)
        return project_planar_cells(*args, **kwargs)

    monkeypatch.setattr(ops, "project_planar_cells", record)
    for dtype in (torch.float32, torch.float64):
        origin = torch.tensor([[0., 0., 1.]], dtype=dtype, device="cuda")
        hit = SimpleNamespace(points=origin, sites=origin.new_zeros(1, dtype=torch.long))
        grid = SimpleNamespace(to_world=torch.eye(3, dtype=dtype, device="cuda"),
                               center=origin.new_zeros(3), cell_size=origin.new_ones(2),
                               cells_per_dim=(1, 1))
        power = origin.new_ones(1, requires_grad=True)
        for grad in (True, False):
            layer = origin.new_zeros(1, 1)
            with torch.set_grad_enabled(grad):
                _add_cells(grid, layer, hit, -origin, origin.new_full((1,), 2.), power, .25, True)
            assert layer.item() == .25
            if grad:
                assert torch.autograd.grad(layer.sum(), power)[0].item() == .25
    assert calls == [torch.float32]
