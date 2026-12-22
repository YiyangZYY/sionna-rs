"""Tests for sionna_rs.rt antenna patterns and arrays verified against native sionna.rt 2.2.1."""

from __future__ import annotations

import numpy as np
import pytest
import torch

mi = pytest.importorskip("mitsuba")
srt = pytest.importorskip("sionna.rt")

from sionna_rs.rt.antenna_array import AntennaArray, PlanarArray
from sionna_rs.rt.antenna_pattern import (
    DipolePattern,
    HW_DipolePattern,
    IsoPattern,
    PolarizedAntennaPattern,
    TR38901Pattern,
    antenna_pattern_registry,
    antenna_pattern_to_world_implicit,
    polarization_model_1,
    polarization_model_2,
    v_dipole_pattern,
    v_hw_dipole_pattern,
    v_iso_pattern,
    v_tr38901_pattern,
)
from sionna_rs.rt.utils.geometry import rotation_matrix

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _mi_cpx_to_np(z: mi.Complex2f) -> np.ndarray:
    return np.asarray(z.real.numpy(), dtype=np.float32) + 1j * np.asarray(
        z.imag.numpy(), dtype=np.float32
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "pattern_name,cls,v_fn",
    [
        ("iso", IsoPattern, v_iso_pattern),
        ("dipole", DipolePattern, v_dipole_pattern),
        ("hw_dipole", HW_DipolePattern, v_hw_dipole_pattern),
        ("tr38901", TR38901Pattern, v_tr38901_pattern),
    ],
)
@pytest.mark.parametrize("polarization", ["V", "H", "VH", "cross"])
@pytest.mark.parametrize("pol_model", ["tr38901_1", "tr38901_2"])
def test_antenna_patterns_parity(device, pattern_name, cls, v_fn, polarization, pol_model):
    rng = np.random.default_rng(101)
    n = 64
    theta_np = rng.uniform(0.0, np.pi, size=n).astype(np.float32)
    phi_np = rng.uniform(-2.0 * np.pi, 2.0 * np.pi, size=n).astype(np.float32)
    theta_np[0] = 0.0
    theta_np[1] = np.pi
    theta_np[2] = np.pi / 2.0
    phi_np[2] = 0.0

    theta_t = torch.tensor(theta_np, device=device)
    phi_t = torch.tensor(phi_np, device=device)

    pat_rs = cls(polarization=polarization, polarization_model=pol_model)
    pat_reg = antenna_pattern_registry[pattern_name](
        polarization=polarization, polarization_model=pol_model
    )
    pat_mi = srt.antenna_pattern.antenna_pattern_registry.get(pattern_name)(
        polarization=polarization, polarization_model=pol_model
    )

    assert len(pat_rs.patterns) == len(pat_mi.patterns) == len(pat_reg.patterns)

    for idx in range(len(pat_rs.patterns)):
        ct_rs, cp_rs = pat_rs[idx](theta_t, phi_t)
        ct_mi, cp_mi = pat_mi[idx](mi.Float(theta_np), mi.Float(phi_np))
        np.testing.assert_allclose(
            ct_rs.cpu().numpy(), _mi_cpx_to_np(ct_mi), rtol=1e-5, atol=1e-5
        )
        np.testing.assert_allclose(
            cp_rs.cpu().numpy(), _mi_cpx_to_np(cp_mi), rtol=1e-5, atol=1e-5
        )


@pytest.mark.parametrize("device", DEVICES)
def test_antenna_pattern_to_world_implicit_parity(device):
    rng = np.random.default_rng(55)
    n = 32
    k_np = rng.normal(size=(n, 3)).astype(np.float32)
    k_np /= np.linalg.norm(k_np, axis=-1, keepdims=True)
    angles_np = rng.uniform(-np.pi, np.pi, size=(n, 3)).astype(np.float32)

    pat_rs = TR38901Pattern(polarization="cross", polarization_model="tr38901_1")
    pat_mi = srt.antenna_pattern.antenna_pattern_registry.get("tr38901")(
        polarization="cross", polarization_model="tr38901_1"
    )

    to_world_t = rotation_matrix(torch.tensor(angles_np, device=device))
    to_world_mi = srt.utils.rotation_matrix(mi.Point3f(angles_np.T))

    for direction in ("in", "out"):
        f_rs = antenna_pattern_to_world_implicit(
            pat_rs[0], to_world_t, torch.tensor(k_np, device=device), direction
        )
        f_mi = srt.antenna_pattern.antenna_pattern_to_world_implicit(
            pat_mi[0], to_world_mi, mi.Vector3f(k_np.T), direction
        ).numpy().T
        np.testing.assert_allclose(f_rs.cpu().numpy(), f_mi, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("device", DEVICES)
def test_compute_gain_parity(device):
    pat_rs = TR38901Pattern(polarization="V")
    pat_mi = srt.antenna_pattern.antenna_pattern_registry.get("tr38901")(polarization="V")

    d_rs, g_rs, eta_rs = pat_rs.compute_gain(num_samples=200, verbose=False, device=device)
    d_mi, g_mi, eta_mi = pat_mi.compute_gain(num_samples=200, verbose=False)

    np.testing.assert_allclose(float(d_rs.item()), float(d_mi.numpy()[0]), rtol=1e-4)
    np.testing.assert_allclose(float(g_rs.item()), float(g_mi.numpy()[0]), rtol=1e-4)
    np.testing.assert_allclose(float(eta_rs.item()), float(eta_mi.numpy()[0]), rtol=1e-4)


@pytest.mark.parametrize("device", DEVICES)
def test_planar_array_parity(device):
    arr_rs = PlanarArray(
        num_rows=4,
        num_cols=3,
        vertical_spacing=0.6,
        horizontal_spacing=0.5,
        pattern="tr38901",
        polarization="VH",
        device=device,
    )
    arr_mi = srt.PlanarArray(
        num_rows=4,
        num_cols=3,
        vertical_spacing=0.6,
        horizontal_spacing=0.5,
        pattern="tr38901",
        polarization="VH",
    )

    assert arr_rs.num_ant == arr_mi.num_ant == 24
    assert arr_rs.array_size == arr_mi.array_size == 12

    np.testing.assert_allclose(
        arr_rs.normalized_positions.cpu().numpy(),
        arr_mi.normalized_positions.numpy().T,
        atol=1e-6,
    )

    wl = 0.085
    np.testing.assert_allclose(
        arr_rs.positions(wl, expand_patterns=False).cpu().numpy(),
        arr_mi.positions(wl, expand_patterns=False).numpy().T,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        arr_rs.positions(wl, expand_patterns=True).cpu().numpy(),
        arr_mi.positions(wl, expand_patterns=True).numpy().T,
        atol=1e-6,
    )

    orient = [0.4, -0.3, 0.2]
    rot_rs = arr_rs.rotated_positions(wl, orient)
    rot_mi = arr_mi.rotate(wl, mi.Point3f(*orient)).numpy().T
    np.testing.assert_allclose(rot_rs.cpu().numpy(), rot_mi, atol=1e-6)
    np.testing.assert_allclose(
        arr_rs.rotate(wl, orient).cpu().numpy(), rot_mi, atol=1e-6
    )

    # Custom AntennaArray
    custom = AntennaArray(IsoPattern("V"), [[0.0, 0.0, 0.0], [0.0, 0.5, 0.0]], device=device)
    assert custom.num_ant == 2
    assert custom.array_size == 2


def test_polarization_model_aliases_and_custom_pattern():
    theta = torch.tensor([0.5, 1.0])
    phi = torch.tensor([0.2, -0.3])
    v = v_dipole_pattern(theta, phi)
    c1_t, c1_p = polarization_model_1(v, theta, phi, 0.4)
    c2_t, c2_p = polarization_model_2(v, theta, phi, 0.4)
    assert c1_t.shape == (2,) and c1_p.shape == (2,)
    assert c2_t.shape == (2,) and c2_p.shape == (2,)

    custom_pat = PolarizedAntennaPattern(
        v_pattern=v_iso_pattern, polarization="cross", polarization_model=1
    )
    assert len(custom_pat.patterns) == 2
