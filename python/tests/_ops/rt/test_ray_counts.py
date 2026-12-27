"""Compare RT launch sizes with the Rust CPU reference, including partial tiles."""

import pytest
import torch
from conftest import gpu

from sionna_rs._ops.rt.path_solvers import trace_sb_chains
from sionna_rs._ops.rt.radio_map_solvers import trace_radio_map_planar
from sionna_rs.rt import load_scene, scenes


def _trace(device, rays, depth, nx, ny, iso):
    scene = load_scene(scenes.simple_reflector, device=device)
    tx = torch.tensor([[0., 0., 1.], [0.2, 0., 1.]], device=device)
    chains = trace_sb_chains(scene.bvh, tx, num_rays=rays, max_depth=depth)
    # Horizontal measurement plane above the reflector with 1 m cells.
    params = torch.tensor([0., 0., 1.5, 1., 0., 0., 0., 1., 0., 0., 0., 1.,
                           1., 1., nx / 2, ny / 2, 1 / rays], device=device)
    power = None if iso else torch.full((2, rays), 0.25, device=device)
    surface = next(iter(scene.objects.values()))
    reflectivity = torch.full((surface.object_id + 1,), 0.5, device=device)
    cells, gain = trace_radio_map_planar(
        scene.bvh, tx, power, reflectivity, params, num_rays=rays,
        nx=nx, ny=ny, max_depth=depth, coeff=1.,
    )
    # Misses scatter into different padding buckets on CPU and CUDA.
    return chains.cpu(), cells.clamp_max(nx * ny).cpu(), gain.cpu()


def test_cpu_chains_distinguish_both_triangles_of_reflector():
    chains, _, _ = _trace("cpu", 1025, 2, 5, 7, True)
    for tx_chains in chains:
        assert tx_chains[:, 0].unique().tolist() == [-1, 0, 1]
        assert (tx_chains[:, 1] == -1).all()


@gpu
@pytest.mark.parametrize("args", [(1025, 1, 5, 7, True), (2048, 2, 6, 8, False), (1032, 3, 8, 5, True)])
def test_ray_counts_and_array_shapes(args):
    expected = _trace("cpu", *args)
    actual = _trace("cuda", *args)
    assert expected[2].sum() > 0
    for cpu, cuda in zip(expected, actual, strict=True):
        torch.testing.assert_close(cpu, cuda, rtol=1e-5, atol=1e-6)
