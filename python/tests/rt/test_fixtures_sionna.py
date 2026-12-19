"""Offline golden-vector tests for `sionna_rs.rt` against Sionna RT 2.2.1 (`fixtures/rt/core.npz`)."""

import numpy as np
import pytest
import torch
from conftest import gpu, load

import sionna_rs.rt as rs_rt
from sionna_rs.rt.antenna_pattern import (
    v_dipole_pattern,
    v_hw_dipole_pattern,
    v_iso_pattern,
    v_tr38901_pattern,
)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_itu_materials_match_sionna_fixture(device):
    f = load("rt/core.npz")
    mat_names = [str(x) for x in f["mat_names"]]
    freqs = f["mat_freqs"]
    eps_ref = f["mat_eps_r"]
    sig_ref = f["mat_sigma"]

    scene = rs_rt.load_scene(device=device)
    for i, mname in enumerate(mat_names):
        mat = rs_rt.ITURadioMaterial(f"mat_{mname}", mname, thickness=0.1, device=device)
        for j, freq in enumerate(freqs):
            scene.frequency = float(freq)
            mat.scene = scene
            eps_val = float(mat.relative_permittivity.detach().cpu().reshape(-1)[0].item())
            sig_val = float(mat.conductivity.detach().cpu().reshape(-1)[0].item())
            assert np.isclose(eps_val, eps_ref[i, j], rtol=1e-5, atol=1e-5)
            assert np.isclose(sig_val, sig_ref[i, j], rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_antenna_patterns_match_sionna_fixture(device):
    f = load("rt/core.npz")
    theta = torch.from_numpy(f["pat_theta"]).to(device)
    phi = torch.from_numpy(f["pat_phi"]).to(device)

    patterns = {
        "iso": v_iso_pattern,
        "dipole": v_dipole_pattern,
        "hw_dipole": v_hw_dipole_pattern,
        "tr38901": v_tr38901_pattern,
    }
    for name, fn in patterns.items():
        c_th = fn(theta, phi)
        assert np.allclose(
            c_th.detach().cpu().numpy(), f[f"pat_{name}_theta"], atol=1e-5, rtol=1e-5
        )
        assert np.allclose(f[f"pat_{name}_phi"], 0.0, atol=1e-6)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_street_canyon_paths_match_sionna_fixture(device):
    f = load("rt/core.npz")
    scene = rs_rt.load_scene(rs_rt.scenes.simple_street_canyon, device=device)
    scene.tx_array = rs_rt.PlanarArray(
        num_rows=1, num_cols=1, pattern="iso", polarization="V", device=device
    )
    scene.rx_array = rs_rt.PlanarArray(
        num_rows=1, num_cols=1, pattern="iso", polarization="V", device=device
    )
    scene.add(rs_rt.Transmitter("tx", position=f["canyon_tx"].tolist(), device=device))
    scene.add(rs_rt.Receiver("rx", position=f["canyon_rx"].tolist(), device=device))

    paths = rs_rt.PathSolver()(
        scene,
        max_depth=2,
        samples_per_src=200_000,
        los=True,
        specular_reflection=True,
        diffuse_reflection=False,
        refraction=False,
    )
    a_re, a_im = paths.a
    a = (a_re + 1j * a_im).detach().cpu().numpy().reshape(-1)
    tau = paths.tau.detach().cpu().numpy().reshape(-1)
    valid = paths.valid.detach().cpu().numpy().reshape(-1).astype(bool)

    tau_v = tau[valid]
    amp_v = np.abs(a[valid])
    order = np.argsort(tau_v)
    tau_v = tau_v[order]
    amp_v = amp_v[order]

    ref_tau = f["canyon_tau"]
    ref_amp = f["canyon_amp"]
    assert len(tau_v) == len(ref_tau)
    assert np.allclose(tau_v, ref_tau, rtol=1e-4, atol=1e-9)
    assert np.allclose(amp_v, ref_amp, rtol=2e-2, atol=1e-7)
