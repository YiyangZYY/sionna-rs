"""Tests for `sionna_rs.rt.path_solvers` (`PathSolver`, `Paths`), verified against `sionna.rt`."""

import math

import numpy as np
import pytest
import torch

from sionna_rs.rt import (
    PlanarArray,
    Receiver,
    Transmitter,
    load_scene,
    scenes,
)
from sionna_rs.rt.constants import SPEED_OF_LIGHT
from sionna_rs.rt.path_solvers import PathSolver

DEVICES = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("option", [{"diffraction": True}, {"synthetic_array": False}])
def test_path_solver_rejects_unsupported_propagation(option):
    with pytest.raises(NotImplementedError, match=next(iter(option))):
        PathSolver()(load_scene(scenes.empty), **option)


@pytest.mark.parametrize("device", DEVICES)
def test_empty_scene_los_matches_friis_and_sionna(device):
    ref_rt = pytest.importorskip("sionna.rt")

    scene = load_scene(scenes.empty, device=device)
    scene.frequency = 3.5e9
    scene.tx_array = PlanarArray(
        num_rows=1, num_cols=2, vertical_spacing=0.5, horizontal_spacing=0.5,
        pattern="iso", polarization="V",
    )
    scene.rx_array = PlanarArray(
        num_rows=1, num_cols=2, vertical_spacing=0.5, horizontal_spacing=0.5,
        pattern="iso", polarization="V",
    )
    scene.add(Transmitter("tx", position=[0.0, 0.0, 10.0]))
    scene.add(Receiver("rx", position=[20.0, 0.0, 10.0]))

    solver = PathSolver()
    paths = solver(scene, max_depth=1, samples_per_src=1024)

    assert paths.num_rx == 1 and paths.num_tx == 1
    assert paths.num_rx_ant == 2 and paths.num_tx_ant == 2
    assert paths.num_paths == 1
    assert bool(paths.valid[0, 0, 0].item())

    # Exact Friis magnitude & delay
    dist = 20.0
    wl = SPEED_OF_LIGHT / 3.5e9
    expected_tau = dist / SPEED_OF_LIGHT
    expected_mag = wl / (4.0 * math.pi * dist)
    torch.testing.assert_close(
        paths.tau[0, 0, 0].cpu(), torch.tensor(expected_tau), rtol=1e-5, atol=1e-12
    )
    torch.testing.assert_close(
        paths.a_complex.abs().cpu(),
        torch.full((1, 2, 1, 2, 1), expected_mag),
        rtol=1e-4,
        atol=1e-7,
    )

    # Compare complex CFR against native sionna.rt
    ref_scene = ref_rt.load_scene()
    ref_scene.frequency = 3.5e9
    ref_scene.tx_array = ref_rt.PlanarArray(
        num_rows=1, num_cols=2, vertical_spacing=0.5, horizontal_spacing=0.5,
        pattern="iso", polarization="V",
    )
    ref_scene.rx_array = ref_rt.PlanarArray(
        num_rows=1, num_cols=2, vertical_spacing=0.5, horizontal_spacing=0.5,
        pattern="iso", polarization="V",
    )
    ref_scene.add(ref_rt.Transmitter("tx", position=[0.0, 0.0, 10.0]))
    ref_scene.add(ref_rt.Receiver("rx", position=[20.0, 0.0, 10.0]))
    ref_paths = ref_rt.PathSolver()(ref_scene, max_depth=1, samples_per_src=1024)

    freqs = torch.linspace(-5e6, 5e6, 16, device=device)
    h_rs = paths.cfr(freqs, normalize_delays=False).cpu().numpy()
    h_ref = ref_paths.cfr(freqs.cpu().numpy(), normalize_delays=False, out_type="numpy")
    np.testing.assert_allclose(np.abs(h_rs), np.abs(h_ref), rtol=1e-3, atol=1e-6)


@pytest.mark.parametrize("device", DEVICES)
def test_simple_reflector_matches_sionna_rt(device):
    ref_rt = pytest.importorskip("sionna.rt")

    scene = load_scene(scenes.simple_reflector, device=device)
    scene.frequency = 3.5e9
    scene.tx_array = PlanarArray(
        num_rows=1, num_cols=1, vertical_spacing=0.5, horizontal_spacing=0.5,
        pattern="iso", polarization="V",
    )
    scene.rx_array = PlanarArray(
        num_rows=1, num_cols=1, vertical_spacing=0.5, horizontal_spacing=0.5,
        pattern="iso", polarization="V",
    )
    scene.add(Transmitter("tx", position=[-1.0, 0.0, 1.0]))
    scene.add(Receiver("rx", position=[1.0, 0.0, 1.0]))

    paths = PathSolver()(scene, max_depth=2, samples_per_src=4096, refraction=False)
    assert paths.num_paths == 2  # LoS + 1 specular reflection

    ref_scene = ref_rt.load_scene(ref_rt.scene.simple_reflector)
    ref_scene.frequency = 3.5e9
    ref_scene.tx_array = ref_rt.PlanarArray(
        num_rows=1, num_cols=1, vertical_spacing=0.5, horizontal_spacing=0.5,
        pattern="iso", polarization="V",
    )
    ref_scene.rx_array = ref_rt.PlanarArray(
        num_rows=1, num_cols=1, vertical_spacing=0.5, horizontal_spacing=0.5,
        pattern="iso", polarization="V",
    )
    ref_scene.add(ref_rt.Transmitter("tx", position=[-1.0, 0.0, 1.0]))
    ref_scene.add(ref_rt.Receiver("rx", position=[1.0, 0.0, 1.0]))
    ref_paths = ref_rt.PathSolver()(ref_scene, max_depth=2, samples_per_src=4096, refraction=False)

    # Sort paths by delay for order-independent comparison
    tau_rs = np.sort(paths.tau[0, 0].detach().cpu().numpy())
    tau_ref = np.sort(np.asarray(ref_paths.tau).reshape(-1))
    np.testing.assert_allclose(tau_rs, tau_ref, rtol=1e-4, atol=1e-11)

    # Compare wideband CFR (combines complex LoS + reflected field coherently!)
    freqs = np.linspace(-10e6, 10e6, 32, dtype=np.float32)
    cfr_rs = paths.cfr(freqs, normalize_delays=False, out_type="numpy").reshape(-1)
    cfr_ref = ref_paths.cfr(freqs, normalize_delays=False, out_type="numpy").reshape(-1)
    np.testing.assert_allclose(np.abs(cfr_rs), np.abs(cfr_ref), rtol=2e-2, atol=1e-6)


def test_box_and_street_canyon_multibounce_and_taps():
    scene = load_scene(scenes.simple_street_canyon, device="cpu")
    scene.frequency = 3.5e9
    scene.tx_array = PlanarArray(
        num_rows=1, num_cols=2, vertical_spacing=0.5, horizontal_spacing=0.5,
        pattern="tr38901", polarization="cross",
    )
    scene.rx_array = PlanarArray(
        num_rows=1, num_cols=1, vertical_spacing=0.5, horizontal_spacing=0.5,
        pattern="dipole", polarization="V",
    )
    scene.add(Transmitter("tx", position=[0.0, 0.0, 15.0]))
    scene.add(Receiver("rx", position=[30.0, 5.0, 1.5], velocity=[10.0, 0.0, 0.0]))

    paths = PathSolver()(scene, max_depth=3, samples_per_src=4096, refraction=False)
    assert paths.num_paths >= 2
    a_t, tau = paths.cir(sampling_frequency=15e3, num_time_steps=4)
    assert a_t.shape == (1, 1, 1, 4, paths.num_paths, 4)
    assert tau.shape == (1, 1, paths.num_paths)

    h_taps = paths.taps(bandwidth=20e6, l_min=-2, l_max=10, sampling_frequency=15e3, num_time_steps=4)
    assert h_taps.shape == (1, 1, 1, 4, 4, 13)
    assert torch.isfinite(h_taps.real).all() and torch.isfinite(h_taps.imag).all()


@pytest.mark.parametrize("device", DEVICES)
def test_moving_reflector_doppler_and_velocity_gradient(device):
    # Sionna RT 2.2.1 simple_reflector, symmetric incidence at 45 degrees.
    # A rising reflector shortens both legs and leaves the direct ray unchanged.
    scene = load_scene(scenes.simple_reflector, device=device)
    scene.frequency = 3.5e9
    scene.tx_array = scene.rx_array = PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
    scene.add(Transmitter("tx", position=[-1.0, 0.0, 1.0]))
    scene.add(Receiver("rx", position=[1.0, 0.0, 1.0]))
    velocity = torch.tensor([0., 0., 2.], device=device, requires_grad=True)
    next(iter(scene.objects.values())).velocity = velocity
    paths = PathSolver()(scene, max_depth=2, samples_per_src=2048, refraction=False)
    shift = paths.doppler.flatten()[paths.tau.flatten().argsort()]
    slope = math.sqrt(2) / scene.wavelength
    torch.testing.assert_close(shift, velocity.new_tensor([0., 2 * slope]))
    grad, = torch.autograd.grad(shift.sum(), velocity)
    torch.testing.assert_close(grad, velocity.new_tensor([0., 0., slope]))


def test_path_solver_differentiable_wrt_material():
    scene = load_scene(scenes.simple_reflector, device="cpu")
    scene.frequency = 3.5e9
    scene.tx_array = PlanarArray(
        num_rows=1, num_cols=1, vertical_spacing=0.5, horizontal_spacing=0.5,
        pattern="iso", polarization="V",
    )
    scene.rx_array = PlanarArray(
        num_rows=1, num_cols=1, vertical_spacing=0.5, horizontal_spacing=0.5,
        pattern="iso", polarization="V",
    )
    scene.add(Transmitter("tx", position=[-1.0, 0.0, 1.0]))
    scene.add(Receiver("rx", position=[1.0, 0.0, 1.0]))

    obj = next(iter(scene.objects.values()))
    from sionna_rs.rt.radio_materials import RadioMaterial

    mat = RadioMaterial("test_dielectric", relative_permittivity=5.0, conductivity=0.05)
    obj.radio_material = mat
    paths = PathSolver()(scene, max_depth=1, samples_per_src=2048, los=False, refraction=False)
    loss = (paths.a[0] ** 2 + paths.a[1] ** 2).sum()
    loss.backward()
    assert mat._eta_r.grad is not None
    assert mat._eta_r.grad.abs().item() > 0.0
