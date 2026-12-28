"""Large LoS coverage checks against Friis and Sionna RT-style full maps."""

import math

import torch
from torch.utils._python_dispatch import TorchDispatchMode

import sionna_rs.rt as rt


def test_ten_thousand_transmitters_keep_weak_interference_and_tie_order():
    # Co-located isotropic sites have identical path gains. Only their powers differ.
    scene = rt.Scene()
    scene.tx_array = rt.PlanarArray(1, 1)
    n = 10_000
    positions = torch.tensor([0., 0., 10.]).expand(n, 3)
    powers = torch.full((n,), -90.)
    powers[-1] = 30.
    scene.set_transmitters(positions, powers_dbm=powers)
    bvh = scene.bvh
    solver = rt.RadioMapSolver()
    options = dict(center=[0., 0., 0.], size=[5., 3.], cell_size=[1., 1.], max_depth=0,
                   output="coverage", tx_batch_size=128, cell_batch_size=7)
    result = solver(scene, **options)
    distance = (result.cell_centers.double() - positions[0]).norm(dim=-1)
    gain = (scene.wavelength / (4 * math.pi * distance)).square()
    weak = (10. ** ((powers[:-1].double() - 30.) / 10.)).sum() * gain
    assert (result.cell_ind == n - 1).all()
    assert (result.interference > 0).all()
    torch.testing.assert_close(result.rss.double(), gain, rtol=2e-5, atol=0.)
    torch.testing.assert_close(result.interference.double(), weak, rtol=2e-5, atol=0.)
    torch.testing.assert_close(result.sinr.double(), gain / (weak + scene.thermal_noise_power),
                               rtol=2e-5, atol=0.)

    scene.update_transmitters("tx127", powers_dbm=30.)
    assert (solver(scene, **options).cell_ind == 127).all()
    scene.update_transmitters(powers_dbm=-torch.inf)
    muted = solver(scene, **options)
    assert (muted.cell_ind == -1).all() and not muted.sinr.any()
    assert scene.bvh is bvh


def test_coverage_never_materializes_a_batch_by_grid_tensor():
    # These dimensions leave room for geometry, rotations and every tile, but
    # a single [batch, cells] allocation would exceed the limit.
    batch, side = 11, 16

    class CheckSize(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            for t in out if isinstance(out, (tuple, list)) else (out,):
                if isinstance(t, torch.Tensor):
                    assert t.numel() < batch * side**2, (func, t.shape)
            return out

    scene = rt.Scene()
    scene.tx_array = rt.PlanarArray(1, 2)
    scene.set_transmitters(torch.arange(37 * 3).reshape(37, 3))
    with CheckSize():
        result = rt.RadioMapSolver()(
            scene, center=[0., 0., 0.], size=[side, side], cell_size=[1., 1.], max_depth=0,
            precoding_vec=torch.ones(2), output="coverage", tx_batch_size=batch, cell_batch_size=17,
        )
    assert result.cell_ind.shape == (side, side)
