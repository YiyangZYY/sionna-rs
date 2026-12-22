#
# SPDX-FileCopyrightText: Copyright (c) 2021-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""Tests for pure-PyTorch Sionna-RS RT radio materials and scattering patterns,
verified directly against native ``sionna.rt`` 2.2.1 on CPU and CUDA.
"""

from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest
import torch

dr = pytest.importorskip("drjit")
mi = pytest.importorskip("mitsuba")
srt = pytest.importorskip("sionna.rt")
from sionna.rt.constants import InteractionType as SRTInteractionType
from sionna.rt.radio_materials.itu import itu_material as srt_itu_material
from sionna.rt.utils import (
    complex_relative_permittivity as srt_complex_eps,
    itu_coefficients_single_layer_slab as srt_itu_slab,
    spectrum_to_matrix_4f,
)

from sionna_rs.rt.radio_materials import (
    ITU_MATERIALS_PROPERTIES,
    AbsorberMaterial,
    AbsorberRadioMaterial,
    BackscatteringPattern,
    DirectivePattern,
    ITURadioMaterial,
    LambertianPattern,
    RadioMaterial,
    RadioMaterialBase,
    ScatteringPattern,
    complex_relative_permittivity,
    itu_coefficients_single_layer_slab,
    itu_material_properties,
    register_scattering_pattern,
    scattering_pattern_registry,
)

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


###############################################################################
# Helpers to evaluate native sionna.rt RadioMaterial
###############################################################################


def _dr_matrix4f_to_numpy(m: mi.Matrix4f, n: int) -> np.ndarray:
    """Convert a vectorized ``mi.Matrix4f`` (width ``n``) to shape ``(n, 4, 4)``."""
    out = np.zeros((n, 4, 4), dtype=np.float32)
    for r in range(4):
        for c in range(4):
            val = np.asarray(m[r, c].numpy(), dtype=np.float32)
            out[:, r, c] = val
    return out


def _srt_eval_material(
    srt_mat: srt.RadioMaterial,
    interaction_type: int,
    ki_local_np: np.ndarray,
    ko_world_np: np.ndarray,
    to_world_np: np.ndarray,
    ei_np: np.ndarray | None = None,
    solid_angle_np: np.ndarray | None = None,
) -> np.ndarray:
    """Evaluate native ``sionna.rt.RadioMaterial.eval`` and return ``(N, 4, 4)`` numpy array."""
    n = ki_local_np.shape[0]
    si = dr.zeros(mi.SurfaceInteraction3f, n)
    si.wi = mi.Vector3f(ki_local_np[:, 0], ki_local_np[:, 1], ki_local_np[:, 2])

    s_vec = mi.Vector3f(to_world_np[:, 0, 0], to_world_np[:, 1, 0], to_world_np[:, 2, 0])
    t_vec = mi.Vector3f(to_world_np[:, 0, 1], to_world_np[:, 1, 1], to_world_np[:, 2, 1])
    n_vec = mi.Vector3f(to_world_np[:, 0, 2], to_world_np[:, 1, 2], to_world_np[:, 2, 2])
    si.sh_frame = mi.Frame3f(s_vec, t_vec, n_vec)

    inter_u32 = dr.full(mi.UInt32, interaction_type, n)
    si.dp_du = mi.Vector3f(
        dr.zeros(mi.Float, n),
        dr.zeros(mi.Float, n),
        dr.reinterpret_array(mi.Float, inter_u32),
    )

    if ei_np is not None:
        si.duv_dx = mi.Vector2f(ei_np[:, 0], ei_np[:, 1])
        si.duv_dy = mi.Vector2f(ei_np[:, 2], ei_np[:, 3])
    if solid_angle_np is not None:
        si.t = mi.Float(solid_angle_np)

    wo = mi.Vector3f(ko_world_np[:, 0], ko_world_np[:, 1], ko_world_np[:, 2])
    ctx = mi.BSDFContext()
    ctx.component = interaction_type
    spec = srt_mat.eval(ctx, si, wo)
    m4 = spectrum_to_matrix_4f(spec)
    return _dr_matrix4f_to_numpy(m4, n)


def _random_orthonormal_frames(rng: np.random.Generator, n: int) -> np.ndarray:
    """Generate ``n`` random right-handed 3x3 rotation matrices (columns = s, t, n)."""
    frames = np.zeros((n, 3, 3), dtype=np.float32)
    for i in range(n):
        a = rng.normal(size=(3, 3))
        q, _ = np.linalg.qr(a)
        if np.linalg.det(q) < 0:
            q[:, 0] = -q[:, 0]
        frames[i] = q.astype(np.float32)
    return frames


###############################################################################
# 1. Zero Mitsuba / Dr.Jit / native Sionna imports
###############################################################################


def test_zero_forbidden_imports():
    pkg_dir = Path(__file__).parents[2] / "sionna_rs" / "rt" / "radio_materials"
    py_files = sorted(pkg_dir.glob("*.py"))
    assert len(py_files) == 7

    forbidden = {"mitsuba", "drjit", "sionna"}
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top not in forbidden, f"Forbidden import {alias.name} in {path.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                assert top not in forbidden, f"Forbidden import from {node.module} in {path.name}"


###############################################################################
# 2. ITU-R P.2040-3/4 material properties
###############################################################################


@pytest.mark.parametrize("device", DEVICES)
def test_itu_material_properties_matches_sionna(device: str):
    test_cases = [
        ("vacuum", [1e6, 3.5e9, 28e9, 100e9]),
        ("concrete", [1e9, 3.5e9, 28e9, 100e9, 140e9, 300e9]),
        ("brick", [1e9, 3.5e9, 28e9, 40e9, 150e9]),
        ("plasterboard", [1e9, 3.5e9, 60e9, 150e9, 350e9]),
        ("wood", [1e6, 3.5e9, 28e9, 150e9, 380e9]),
        ("glass", [1e8, 3.5e9, 28e9, 150e9, 250e9, 420e9]),
        ("clear_acrylic", [120e9, 300e9]),
        ("ceiling_board", [1e9, 28e9, 150e9, 250e9, 420e9]),
        ("chipboard", [1e9, 28e9, 150e9]),
        ("plywood", [1e9, 28e9, 150e9, 360e9]),
        ("marble", [1e9, 28e9, 150e9, 360e9]),
        ("floorboard", [60e9, 150e9, 250e9, 350e9, 420e9]),
        ("vinyl_tile", [1e9, 28e9]),
        ("carpet_tile", [1e9, 28e9]),
        ("asphalt_concrete", [1e9, 28e9]),
        ("metal", [1e9, 3.5e9, 28e9, 100e9]),
        ("very_dry_ground", [1e9, 3.5e9, 10e9]),
        ("medium_dry_ground", [1e9, 3.5e9, 10e9]),
        ("wet_ground", [1e9, 3.5e9, 10e9]),
    ]
    assert set(t[0] for t in test_cases) == set(ITU_MATERIALS_PROPERTIES.keys())

    for mat_name, freqs in test_cases:
        for freq in freqs:
            eta_r, sigma = itu_material_properties(
                mat_name, freq, dtype=torch.float32, device=device
            )
            assert eta_r.device.type == device
            assert sigma.device.type == device

            ref_eta_r, ref_sigma = srt_itu_material(mat_name, mi.Float(freq))
            np.testing.assert_allclose(
                eta_r.cpu().item(), float(ref_eta_r[0]), rtol=1e-5, atol=1e-6
            )
            np.testing.assert_allclose(
                sigma.cpu().item(), float(ref_sigma[0]), rtol=1e-5, atol=1e-6
            )


def test_itu_material_properties_errors():
    with pytest.raises(ValueError, match="Unknown ITU material"):
        itu_material_properties("unobtanium", 3.5e9)

    with pytest.raises(ValueError, match="not defined for this frequency"):
        itu_material_properties("wet_ground", 28e9)


###############################################################################
# 3. Complex relative permittivity & Fresnel slab coefficients
###############################################################################


@pytest.mark.parametrize("device", DEVICES)
def test_complex_relative_permittivity_matches_sionna(device: str):
    freqs = [1e9, 3.5e9, 28e9, 60e9]
    params = [
        (5.24, 0.123),
        (1.0, 1e7),
        (15.0, 0.27),
        (1.0, 0.0),
    ]
    for eta_r_v, sigma_v in params:
        mat = RadioMaterial(
            name="m",
            relative_permittivity=eta_r_v,
            conductivity=sigma_v,
            dtype=torch.float32,
            device=device,
        )
        for freq in freqs:
            eta = mat.complex_relative_permittivity(freq)
            assert eta.device.type == device
            omega = 2.0 * math.pi * freq
            ref_eta = srt_complex_eps(
                mi.Float(eta_r_v), mi.Float(sigma_v), mi.Float(omega)
            )
            ref_c = complex(float(ref_eta.real[0]), float(ref_eta.imag[0]))
            got_c = complex(eta.real.cpu().item(), eta.imag.cpu().item())
            np.testing.assert_allclose(got_c.real, ref_c.real, rtol=1e-6, atol=1e-7)
            np.testing.assert_allclose(got_c.imag, ref_c.imag, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("device", DEVICES)
def test_itu_slab_fresnel_coefficients_match_sionna(device: str):
    cos_theta_np = np.linspace(0.05, 1.0, 32, dtype=np.float32)
    freq = 3.5e9
    wavelength = 299792458.0 / freq
    omega = 2.0 * math.pi * freq

    for eta_r_v, sigma_v, d_v in [
        (5.24, 0.12, 0.15),
        (6.31, 0.02, 0.01),
        (30.0, 0.8, 0.25),
        (1.0, 1e7, 0.05),
    ]:
        cos_t = torch.tensor(cos_theta_np, dtype=torch.float32, device=device)
        eta = complex_relative_permittivity(
            torch.tensor(eta_r_v, dtype=torch.float32, device=device),
            torch.tensor(sigma_v, dtype=torch.float32, device=device),
            torch.tensor(omega, dtype=torch.float32, device=device),
        )
        d = torch.tensor(d_v, dtype=torch.float32, device=device)
        wl = torch.tensor(wavelength, dtype=torch.float32, device=device)
        r_te, r_tm, t_te, t_tm = itu_coefficients_single_layer_slab(cos_t, eta, d, wl)

        ref_eta = srt_complex_eps(mi.Float(eta_r_v), mi.Float(sigma_v), mi.Float(omega))
        ref_r_te, ref_r_tm, ref_t_te, ref_t_tm = srt_itu_slab(
            mi.Float(cos_theta_np), ref_eta, mi.Float(d_v), mi.Float(wavelength)
        )

        for got, ref in [
            (r_te, ref_r_te),
            (r_tm, ref_r_tm),
            (t_te, ref_t_te),
            (t_tm, ref_t_tm),
        ]:
            got_np = got.detach().cpu().numpy()
            ref_np = np.asarray(ref.real.numpy()) + 1j * np.asarray(ref.imag.numpy())
            np.testing.assert_allclose(got_np.real, ref_np.real, rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(got_np.imag, ref_np.imag, rtol=1e-5, atol=1e-5)


###############################################################################
# 4. Fresnel Reflection & Refraction Jones Matrices vs native sionna.rt
###############################################################################


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("rotated_frame", [False, True])
def test_eval_reflection_and_refraction_match_sionna(device: str, rotated_frame: bool):
    rng = np.random.default_rng(42)
    n = 16

    # Incident directions in local frame (z < 0, pointing toward surface)
    xy = rng.uniform(-0.85, 0.85, size=(n, 2)).astype(np.float32)
    z = -np.sqrt(np.clip(1.0 - np.sum(xy**2, axis=-1, keepdims=True), 0.05, 1.0)).astype(np.float32)
    ki_local_np = np.concatenate([xy, z], axis=-1)
    ki_local_np /= np.linalg.norm(ki_local_np, axis=-1, keepdims=True)
    # Include exact normal incidence in sample 0
    ki_local_np[0] = np.array([0.0, 0.0, -1.0], dtype=np.float32)

    if rotated_frame:
        to_world_np = _random_orthonormal_frames(rng, n)
    else:
        to_world_np = np.broadcast_to(np.eye(3, dtype=np.float32), (n, 3, 3)).copy()

    ki_world_np = np.einsum("nij,nj->ni", to_world_np, ki_local_np)
    n_hat_np = to_world_np[:, :, 2]

    # Specular reflection & refraction outgoing directions in world frame
    ko_refl_local_np = ki_local_np.copy()
    ko_refl_local_np[:, 2] = -ko_refl_local_np[:, 2]
    ko_refl_world_np = np.einsum("nij,nj->ni", to_world_np, ko_refl_local_np)
    ko_refr_world_np = ki_world_np.copy()

    for eta_r, sigma, thickness, s_coeff in [
        (5.24, 0.12, 0.1, 0.0),
        (5.24, 0.12, 0.15, 0.4),
        (6.31, 0.02, 0.02, 0.25),
        (1.0, 1e7, 0.05, 0.1),
    ]:
        mat = RadioMaterial(
            name="test_mat",
            relative_permittivity=eta_r,
            conductivity=sigma,
            thickness=thickness,
            scattering_coefficient=s_coeff,
            dtype=torch.float32,
            device=device,
        )
        srt_mat = srt.RadioMaterial(
            name="test_mat",
            relative_permittivity=eta_r,
            conductivity=sigma,
            thickness=thickness,
            scattering_coefficient=s_coeff,
        )

        ki_t = torch.tensor(ki_world_np, dtype=torch.float32, device=device)
        n_t = torch.tensor(n_hat_np, dtype=torch.float32, device=device)
        tw_t = torch.tensor(to_world_np, dtype=torch.float32, device=device)

        j_refl = mat.eval_reflection(ki_t, n_t, to_world=tw_t)
        j_refr = mat.eval_refraction(ki_t, n_t, to_world=tw_t)

        assert j_refl.shape == (n, 4, 4)
        assert j_refr.shape == (n, 4, 4)
        assert j_refl.device.type == device
        assert j_refr.device.type == device

        ref_refl = _srt_eval_material(
            srt_mat, SRTInteractionType.SPECULAR, ki_local_np, ko_refl_world_np, to_world_np
        )
        ref_refr = _srt_eval_material(
            srt_mat, SRTInteractionType.REFRACTION, ki_local_np, ko_refr_world_np, to_world_np
        )

        np.testing.assert_allclose(
            j_refl.detach().cpu().numpy(), ref_refl, rtol=1e-4, atol=1e-5
        )
        np.testing.assert_allclose(
            j_refr.detach().cpu().numpy(), ref_refr, rtol=1e-4, atol=1e-5
        )


###############################################################################
# 5. Diffuse Reflection Jones Matrix vs native sionna.rt
###############################################################################


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "pattern_name,pattern_kwargs",
    [
        ("lambertian", {}),
        ("directive", {"alpha_r": 10}),
        ("backscattering", {"alpha_r": 6, "alpha_i": 12, "lambda_": 0.65}),
    ],
)
def test_eval_diffuse_matches_sionna(device: str, pattern_name: str, pattern_kwargs: dict):
    rng = np.random.default_rng(123)
    n = 12

    xy_i = rng.uniform(-0.7, 0.7, size=(n, 2)).astype(np.float32)
    z_i = -np.sqrt(1.0 - np.sum(xy_i**2, axis=-1, keepdims=True)).astype(np.float32)
    ki_local_np = np.concatenate([xy_i, z_i], axis=-1)

    xy_o = rng.uniform(-0.7, 0.7, size=(n, 2)).astype(np.float32)
    z_o = np.sqrt(1.0 - np.sum(xy_o**2, axis=-1, keepdims=True)).astype(np.float32)
    ko_local_np = np.concatenate([xy_o, z_o], axis=-1)

    to_world_np = _random_orthonormal_frames(rng, n)
    ki_world_np = np.einsum("nij,nj->ni", to_world_np, ki_local_np)
    ko_world_np = np.einsum("nij,nj->ni", to_world_np, ko_local_np)
    n_hat_np = to_world_np[:, :, 2]

    ei_np = rng.normal(size=(n, 4)).astype(np.float32)
    solid_angle_np = rng.uniform(0.01, 0.5, size=(n,)).astype(np.float32)

    mat = RadioMaterial(
        name="diff_mat",
        relative_permittivity=5.24,
        conductivity=0.12,
        thickness=0.1,
        scattering_coefficient=0.45,
        xpd_coefficient=0.3,
        scattering_pattern=pattern_name,
        dtype=torch.float32,
        device=device,
        **pattern_kwargs,
    )
    srt_mat = srt.RadioMaterial(
        name="diff_mat",
        relative_permittivity=5.24,
        conductivity=0.12,
        thickness=0.1,
        scattering_coefficient=0.45,
        xpd_coefficient=0.3,
        scattering_pattern=pattern_name,
        **pattern_kwargs,
    )

    j_diff = mat.eval_diffuse(
        torch.tensor(ki_world_np, dtype=torch.float32, device=device),
        torch.tensor(ko_world_np, dtype=torch.float32, device=device),
        torch.tensor(n_hat_np, dtype=torch.float32, device=device),
        torch.tensor(ei_np, dtype=torch.float32, device=device),
        torch.tensor(solid_angle_np, dtype=torch.float32, device=device),
        to_world=torch.tensor(to_world_np, dtype=torch.float32, device=device),
    )
    ref_diff = _srt_eval_material(
        srt_mat,
        SRTInteractionType.DIFFUSE,
        ki_local_np,
        ko_world_np,
        to_world_np,
        ei_np=ei_np,
        solid_angle_np=solid_angle_np,
    )

    assert j_diff.shape == (n, 4, 4)
    assert j_diff.device.type == device
    np.testing.assert_allclose(
        j_diff.detach().cpu().numpy(), ref_diff, rtol=1e-4, atol=1e-5
    )


###############################################################################
# 6. Scattering Patterns vs native sionna.rt
###############################################################################


@pytest.mark.parametrize("device", DEVICES)
def test_scattering_patterns_match_sionna(device: str):
    rng = np.random.default_rng(7)
    n = 32

    xy_i = rng.uniform(-0.8, 0.8, size=(n, 2)).astype(np.float32)
    z_i = -np.sqrt(np.clip(1.0 - np.sum(xy_i**2, axis=-1, keepdims=True), 0.05, 1.0)).astype(np.float32)
    ki_np = np.concatenate([xy_i, z_i], axis=-1)
    ki_np /= np.linalg.norm(ki_np, axis=-1, keepdims=True)

    xy_o = rng.uniform(-0.8, 0.8, size=(n, 2)).astype(np.float32)
    z_o = np.sqrt(np.clip(1.0 - np.sum(xy_o**2, axis=-1, keepdims=True), 0.05, 1.0)).astype(np.float32)
    ko_np = np.concatenate([xy_o, z_o], axis=-1)
    ko_np /= np.linalg.norm(ko_np, axis=-1, keepdims=True)

    ki_mi = mi.Vector3f(ki_np[:, 0], ki_np[:, 1], ki_np[:, 2])
    ko_mi = mi.Vector3f(ko_np[:, 0], ko_np[:, 1], ko_np[:, 2])

    ki_t = torch.tensor(ki_np, dtype=torch.float32, device=device)
    ko_t = torch.tensor(ko_np, dtype=torch.float32, device=device)

    # Also test world-frame rotation invariance via eval(R @ ki, R @ ko, R @ z_hat)
    rot = _random_orthonormal_frames(rng, n)
    ki_rot = torch.tensor(np.einsum("nij,nj->ni", rot, ki_np), dtype=torch.float32, device=device)
    ko_rot = torch.tensor(np.einsum("nij,nj->ni", rot, ko_np), dtype=torch.float32, device=device)
    n_rot = torch.tensor(rot[:, :, 2], dtype=torch.float32, device=device)

    pairs = [
        (LambertianPattern(device=device), srt.LambertianPattern()),
        (DirectivePattern(alpha_r=1, device=device), srt.DirectivePattern(alpha_r=1)),
        (DirectivePattern(alpha_r=10, device=device), srt.DirectivePattern(alpha_r=10)),
        (
            BackscatteringPattern(alpha_r=5, alpha_i=15, lambda_=0.7, device=device),
            srt.BackscatteringPattern(alpha_r=5, alpha_i=15, lambda_=0.7),
        ),
        (
            BackscatteringPattern(alpha_r=20, alpha_i=3, lambda_=0.25, device=device),
            srt.BackscatteringPattern(alpha_r=20, alpha_i=3, lambda_=0.25),
        ),
    ]

    for pat, ref_pat in pairs:
        got_local = pat(ki_t, ko_t)
        got_world = pat.eval(ki_rot, ko_rot, n_rot)
        ref = np.asarray(ref_pat(ki_mi, ko_mi).numpy(), dtype=np.float32)

        assert got_local.device.type == device
        np.testing.assert_allclose(got_local.detach().cpu().numpy(), ref, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(got_world.detach().cpu().numpy(), ref, rtol=1e-4, atol=1e-5)


def test_scattering_pattern_validation_and_registry():
    assert set(["lambertian", "directive", "backscattering"]).issubset(
        set(scattering_pattern_registry.list())
    )

    with pytest.raises(TypeError):
        BackscatteringPattern(alpha_r=1.5)
    with pytest.raises(ValueError):
        BackscatteringPattern(alpha_r=0)
    with pytest.raises(ValueError):
        BackscatteringPattern(alpha_i=0)
    with pytest.raises(ValueError):
        BackscatteringPattern(lambda_=1.2)
    with pytest.raises(ValueError):
        BackscatteringPattern(lambda_=-0.1)

    class _CustomPattern(ScatteringPattern):
        def eval(self, k_i, k_s, n_hat=None):
            _, ks, _ = self._resolve_inputs(k_i, k_s, n_hat)
            return torch.ones(ks.shape[:-1], dtype=ks.dtype, device=ks.device)

    register_scattering_pattern("_test_custom", _CustomPattern)
    try:
        assert scattering_pattern_registry.get("_test_custom") is _CustomPattern
    finally:
        scattering_pattern_registry.unregister("_test_custom")


###############################################################################
# 7. ITURadioMaterial
###############################################################################


@pytest.mark.parametrize("device", DEVICES)
def test_itu_radio_material_frequency_updates(device: str):
    mat = ITURadioMaterial(
        name="mat-wall",
        itu_type="concrete",
        thickness=0.2,
        dtype=torch.float32,
        device=device,
    )
    assert mat.name == "wall"
    assert mat.itu_type == "concrete"
    assert mat.color == ITURadioMaterial.ITU_MATERIAL_COLORS["concrete"]

    # Explicit frequency_update at 3.5 GHz and 28 GHz
    for freq in (3.5e9, 28e9, 140e9):
        mat.frequency_update(freq)
        ref_eta_r, ref_sigma = srt_itu_material("concrete", mi.Float(freq))
        np.testing.assert_allclose(
            mat.relative_permittivity.detach().cpu().item(),
            float(ref_eta_r[0]),
            rtol=1e-6,
            atol=1e-7,
        )
        np.testing.assert_allclose(
            mat.conductivity.detach().cpu().item(),
            float(ref_sigma[0]),
            rtol=1e-6,
            atol=1e-7,
        )

    # Attaching to a scene triggers automatic frequency_update
    class _FakeScene:
        def __init__(self, frequency: float):
            self.frequency = frequency
            self.objects = {}

    fake_scene = _FakeScene(frequency=60e9)
    mat.scene = fake_scene
    ref_eta_r, ref_sigma = srt_itu_material("concrete", mi.Float(60e9))
    np.testing.assert_allclose(
        mat.relative_permittivity.detach().cpu().item(), float(ref_eta_r[0]), rtol=1e-6
    )
    np.testing.assert_allclose(
        mat.conductivity.detach().cpu().item(), float(ref_sigma[0]), rtol=1e-6
    )


###############################################################################
# 8. AbsorberMaterial & RadioMaterialBase
###############################################################################


@pytest.mark.parametrize("device", DEVICES)
def test_absorber_material(device: str):
    with pytest.raises(ValueError, match="`name` is required"):
        AbsorberMaterial()

    with pytest.raises(TypeError):
        RadioMaterialBase(name="abstract")

    assert AbsorberRadioMaterial is AbsorberMaterial

    mat = AbsorberMaterial(
        name="mat-absorber",
        color=(1.0, 0.0, 0.0),
        is_placeholder=True,
        dtype=torch.float32,
        device=device,
    )
    assert mat.name == "absorber"
    assert mat.color == (1.0, 0.0, 0.0)
    assert mat.is_placeholder is True

    ki = torch.tensor([[0.5, 0.0, -math.sqrt(0.75)]] * 4, dtype=torch.float32, device=device)
    ks = torch.tensor([[0.0, 0.5, math.sqrt(0.75)]] * 4, dtype=torch.float32, device=device)
    n_hat = torch.tensor([[0.0, 0.0, 1.0]] * 4, dtype=torch.float32, device=device)
    ei = torch.ones((4, 4), dtype=torch.float32, device=device)

    for j in (
        mat.eval_reflection(ki, n_hat),
        mat.eval_refraction(ki, n_hat),
        mat.eval_diffuse(ki, ks, n_hat, ei, 0.1),
    ):
        assert j.shape == (4, 4, 4)
        assert j.device.type == device
        assert torch.all(j == 0.0)


###############################################################################
# 9. PyTorch Autograd Differentiability
###############################################################################


@pytest.mark.parametrize("device", DEVICES)
def test_differentiability(device: str):
    mat = RadioMaterial(
        name="diff_test",
        relative_permittivity=4.5,
        conductivity=0.05,
        thickness=0.12,
        scattering_coefficient=0.3,
        xpd_coefficient=0.2,
        scattering_pattern="backscattering",
        alpha_r=4,
        alpha_i=6,
        lambda_=torch.tensor(0.6, dtype=torch.float32, device=device, requires_grad=True),
        dtype=torch.float32,
        device=device,
    )

    ki = torch.tensor([[0.4, 0.2, -math.sqrt(1.0 - 0.2)]], dtype=torch.float32, device=device)
    ks = torch.tensor([[-0.2, 0.3, math.sqrt(1.0 - 0.13)]], dtype=torch.float32, device=device)
    n_hat = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float32, device=device)
    ei = torch.tensor([[1.0, 0.5, -0.2, 0.3]], dtype=torch.float32, device=device)

    j_refl = mat.eval_reflection(ki, n_hat, frequency=3.5e9)
    j_refr = mat.eval_refraction(ki, n_hat, frequency=3.5e9)
    j_diff = mat.eval_diffuse(ki, ks, n_hat, ei, solid_angle=0.1, frequency=3.5e9)

    # Note: XPD is an orthogonal rotation matrix, so ||J_diff||_F^2 is invariant
    # to xpd_coefficient; use a polarization-sensitive component of J_diff @ e_i.
    e_diff = torch.einsum("...ij,...j->...i", j_diff, ei)
    loss = j_refl.pow(2).sum() + j_refr.pow(2).sum() + e_diff[..., 0].pow(2).sum()
    loss.backward()

    for param_name, param in [
        ("relative_permittivity", mat.relative_permittivity),
        ("conductivity", mat.conductivity),
        ("thickness", mat.thickness),
        ("scattering_coefficient", mat.scattering_coefficient),
        ("xpd_coefficient", mat.xpd_coefficient),
        ("lambda_", mat.scattering_pattern.lambda_),
    ]:
        assert param.grad is not None, f"Missing gradient for {param_name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient for {param_name}"
        assert param.grad.abs().item() > 0.0, f"Zero gradient for {param_name}"
