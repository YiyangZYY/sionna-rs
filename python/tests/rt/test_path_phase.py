"""Complex CIR phase at the first arrival, following Sionna RT 2.2.1 Paths.cir."""

import math

import numpy as np
import pytest
import torch
from conftest import gpu

import sionna_rs.rt as rt
from sionna_rs.rt.rcs import ConstantRCSSensingTarget, RCSSolver


def _scene(module, distances, device="cpu"):
    scene = module.load_scene(device=device) if module is rt else module.load_scene()
    scene.frequency = 3.5e9
    scene.tx_array = module.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
    scene.rx_array = module.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
    scene.add(module.Transmitter("tx", position=[0.0, 0.0, 1.0]))
    for i, distance in enumerate(distances):
        scene.add(module.Receiver(f"rx{i}", position=[distance, 0.0, 1.0]))
    return scene


def test_los_complex_cir_matches_sionna():
    ref = pytest.importorskip("sionna.rt")
    paths = rt.PathSolver()(_scene(rt, [20.0]), max_depth=1, samples_per_src=1024)
    oracle = ref.PathSolver()(_scene(ref, [20.0]), max_depth=1, samples_per_src=1024)
    for normalize in (True, False):
        a, tau = paths.cir(normalize_delays=normalize, out_type="numpy")
        a_ref, tau_ref = oracle.cir(normalize_delays=normalize, out_type="numpy")
        np.testing.assert_allclose(tau, tau_ref, rtol=1e-6)
        # The absolute phase is sensitive to float32 rounding of the delay.
        np.testing.assert_allclose(a, a_ref, rtol=1e-6 if normalize else 3e-4)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_los_each_receiver_has_its_own_phase_reference(device):
    distances = [20.0, 51.0, 2010.0]
    scene = _scene(rt, distances, device)
    paths = rt.PathSolver()(scene, max_depth=0)
    absolute = paths.a_complex.clone()
    normalized, tau = paths.cir()
    expected = scene.wavelength / (4.0 * math.pi * torch.tensor(distances, device=device))
    torch.testing.assert_close(normalized.flatten(), expected.to(normalized.dtype), rtol=1e-6, atol=0)
    assert torch.count_nonzero(tau) == 0
    raw, raw_tau = paths.cir(normalize_delays=False)
    assert torch.equal(raw[..., 0], absolute)
    assert torch.equal(paths.a_complex, absolute)
    assert torch.equal(raw_tau, paths.tau)


def test_reflection_keeps_phase_relative_to_los_and_material_gradient():
    scene = rt.load_scene(rt.scenes.simple_reflector)
    scene.tx_array = rt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
    scene.rx_array = rt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
    scene.add(rt.Transmitter("tx", position=[-1.0, 0.0, 1.0]))
    scene.add(rt.Receiver("rx", position=[1.0, 0.0, 1.0]))
    mat = rt.RadioMaterial("dielectric", relative_permittivity=5.0, conductivity=0.05)
    next(iter(scene.objects.values())).radio_material = mat
    paths = rt.PathSolver()(scene, max_depth=1, samples_per_src=4096, refraction=False)
    assert paths.num_paths == 2
    a, tau = paths.cir()
    los, reflected = tau.flatten().argsort()
    raw = paths.a_complex.flatten()
    assert a.flatten()[los].imag.abs() < 1e-9
    torch.testing.assert_close(a.flatten()[reflected] / a.flatten()[los], raw[reflected] / raw[los])
    a.flatten()[reflected].abs().backward()
    assert mat._eta_r.grad.abs().item() > 0


def test_sensing_target_phase_tracks_total_distance():
    scene = _scene(rt, [10.0])
    scene.add(ConstantRCSSensingTarget("target", sigma=4.0, xpr_db=None, position=[5.0, 12.0, 1.0]))
    paths = RCSSolver()(scene, max_depth=1)
    normalized, tau = paths.cir()
    assert tau.item() == 0
    # Two 13 m legs, unit co-polarization and real scattering coefficient.
    expected = 2.0 * scene.wavelength / ((4.0 * math.pi) ** 1.5 * 13.0**2)
    assert normalized.item() == pytest.approx(expected, rel=1e-6)
