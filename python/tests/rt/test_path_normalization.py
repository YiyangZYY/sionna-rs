"""Check antenna order and per-link power against Sionna RT 2.2.1's path_solvers/paths.py."""

import math

import numpy as np
import pytest
import torch
from conftest import gpu

import sionna_rs.rt as rt
from sionna_rs.rt.rcs import ConstantRCSSensingTarget, RCSSolver


def _scene(module, device="cpu"):
    scene = module.Scene(device=device) if module is rt else module.load_scene()
    scene.frequency = 3.5e9
    scene.tx_array = module.PlanarArray(num_rows=1, num_cols=2, pattern="iso", polarization="VH")
    scene.rx_array = module.PlanarArray(num_rows=1, num_cols=2, pattern="iso", polarization="VH")
    scene.add(module.Transmitter("tx", position=[0.0, 0.0, 10.0]))
    scene.add(module.Receiver("rx", position=[1.0, 1.0, 10.0]))
    return scene


@pytest.mark.parametrize("sensing", [False, True])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_dual_polarization_order_and_link_power(sensing, device):
    scene = _scene(rt, device)
    if sensing:
        scene.add(ConstantRCSSensingTarget("target", sigma=4.0, xpr_db=None, position=[5., 12., 10.]))
        paths = RCSSolver()(scene, max_depth=1, seed=42)
    else:
        paths = rt.PathSolver()(scene, max_depth=0)

    # Horizontal rays couple V to V and H to H. Sionna groups both V elements
    # before both H elements. Half the pairs carry power, at twice the mean.
    expected = torch.eye(2, device=device).repeat_interleave(2, dim=0).repeat_interleave(2, dim=1) * math.sqrt(2)
    h = paths.cfr(torch.zeros(1), normalize=True)
    taps = paths.taps(20e6, -2, 3, normalize=True)
    torch.testing.assert_close(h[0, :, 0, :, 0, 0].abs(), expected)
    torch.testing.assert_close(taps[0, :, 0, :, 0, 2].abs(), expected)


def test_zero_delay_tap_gradient_is_finite():
    paths = rt.PathSolver()(_scene(rt), max_depth=0)
    paths.tau.requires_grad_()
    taps = paths.taps(20e6, -2, 3)
    grad, = torch.autograd.grad(taps.abs().sum(), paths.tau)
    # A single path has zero relative delay for every absolute delay.
    torch.testing.assert_close(grad, torch.zeros_like(grad))


def test_normalized_mimo_matches_sionna_rt():
    ref = pytest.importorskip("sionna.rt")
    actual = rt.PathSolver()(_scene(rt), max_depth=0)
    expected = ref.PathSolver()(_scene(ref), max_depth=0, samples_per_src=128)
    options = dict(normalize=True, normalize_delays=False, out_type="numpy")
    freqs = np.array([-1e6, 0, 1e6], dtype=np.float32)
    np.testing.assert_allclose(actual.cfr(freqs, **options), expected.cfr(freqs, **options), atol=3e-5)
    np.testing.assert_allclose(actual.taps(20e6, -2, 3, **options),
                               expected.taps(20e6, -2, 3, **options), atol=3e-5)
