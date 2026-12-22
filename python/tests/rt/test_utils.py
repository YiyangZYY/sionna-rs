"""Tests for sionna_rs.rt constants and utils verified against native sionna.rt 2.2.1."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest
import torch

mi = pytest.importorskip("mitsuba")
srt = pytest.importorskip("sionna.rt")

from sionna_rs.rt import constants as rt_const
from sionna_rs.rt.utils import (
    EdgeHasher,
    PlaneHasher,
    angles_to_unit_vec,
    complex_relative_permittivity,
    component_transform,
    cot_times_f_utd,
    cross,
    dbm_to_watt,
    dot,
    f_utd,
    fibonacci_lattice,
    fibonacci_lattice_2d,
    fresnel,
    fresnel_integral,
    fresnel_reflection_coefficients_simplified,
    fresnel_sin_cos_angles,
    fresnel_transmission_coefficients_simplified,
    hash_fnv1a,
    hash_path,
    implicit_basis_vector,
    itu_coefficients_single_layer_slab,
    itu_coefficients_thin_sheet,
    jones_matrix_rotator,
    jones_matrix_rotator_flip_forward,
    jones_matrix_to_world_implicit,
    jones_to_world,
    jones_vec_dot,
    load_mesh,
    look_at_orientation,
    normalize,
    phi_hat,
    point_plane_reflection,
    project_onto_plane,
    r_hat,
    reflection_direction,
    rotate,
    rotate_vector_around_axis,
    rotation_between_bases,
    rotation_matrix,
    theta_hat,
    theta_phi_from_unit_vec,
    to_world_jones_rotator,
    transform_mesh,
    transverse_basis_from_normal,
    vector_plane_reflection,
    watt_to_dbm,
    world_to_jones,
)

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _mi_vec3_to_np(v: mi.Vector3f) -> np.ndarray:
    return np.asarray(v.numpy(), dtype=np.float32).T


def _mi_cpx_to_np(z: mi.Complex2f) -> np.ndarray:
    return np.asarray(z.real.numpy(), dtype=np.float32) + 1j * np.asarray(
        z.imag.numpy(), dtype=np.float32
    )


def _mi_mat_to_np(m) -> np.ndarray:
    arr = np.asarray(m.numpy(), dtype=np.float32)
    # Mitsuba batched MatrixNf has shape (N_rows, N_cols, batch)
    if arr.ndim == 3:
        return np.transpose(arr, (2, 0, 1))
    return arr


def test_no_forbidden_imports_in_rt():
    """Ensure zero imports of mitsuba, drjit, or native sionna inside python/sionna_rs/rt/."""
    rt_dir = Path(__file__).parents[2] / "sionna_rs" / "rt"
    forbidden = {"mitsuba", "drjit", "sionna"}
    py_files = list(rt_dir.rglob("*.py"))
    assert len(py_files) > 0
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    assert root not in forbidden, f"Forbidden import {alias.name} in {path}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".")[0]
                assert root not in forbidden, f"Forbidden import {node.module} in {path}"


def test_constants_match_sionna():
    assert rt_const.InteractionType.NONE == srt.InteractionType.NONE == 0
    assert rt_const.InteractionType.SPECULAR == srt.InteractionType.SPECULAR == 1
    assert rt_const.InteractionType.DIFFUSE == srt.InteractionType.DIFFUSE == 2
    assert rt_const.InteractionType.REFRACTION == srt.InteractionType.REFRACTION == 4
    assert rt_const.InteractionType.DIFFRACTION == srt.InteractionType.DIFFRACTION == 8
    assert rt_const.DEFAULT_FREQUENCY == srt.DEFAULT_FREQUENCY
    assert rt_const.DEFAULT_BANDWIDTH == srt.DEFAULT_BANDWIDTH
    assert rt_const.DEFAULT_TEMPERATURE == srt.DEFAULT_TEMPERATURE
    assert rt_const.INVALID_SHAPE == srt.INVALID_SHAPE
    assert rt_const.INVALID_PRIMITIVE == srt.INVALID_PRIMITIVE
    assert np.isclose(rt_const.EPSILON_FLOAT, float(srt.constants.EPSILON_FLOAT), rtol=1e-6)
    assert np.isclose(rt_const.SPEED_OF_LIGHT, 299792458.0)
    assert np.isclose(rt_const.FREESPACE_IMPEDANCE, 376.730313668, rtol=1e-6)


@pytest.mark.parametrize("device", DEVICES)
def test_geometry_spherical_and_rotations(device):
    rng = np.random.default_rng(42)
    n = 64
    theta_np = rng.uniform(0.05, np.pi - 0.05, size=n).astype(np.float32)
    phi_np = rng.uniform(-np.pi, np.pi, size=n).astype(np.float32)
    angles_np = rng.uniform(-np.pi, np.pi, size=(n, 3)).astype(np.float32)

    theta_t = torch.tensor(theta_np, device=device)
    phi_t = torch.tensor(phi_np, device=device)
    angles_t = torch.tensor(angles_np, device=device)

    # r_hat / angles_to_unit_vec
    r_rs = r_hat(theta_t, phi_t)
    r_ref = _mi_vec3_to_np(srt.utils.r_hat(mi.Float(theta_np), mi.Float(phi_np)))
    np.testing.assert_allclose(r_rs.cpu().numpy(), r_ref, atol=1e-6)
    np.testing.assert_allclose(angles_to_unit_vec(theta_t, phi_t).cpu().numpy(), r_ref, atol=1e-6)

    # theta_hat & phi_hat
    th_rs = theta_hat(theta_t, phi_t)
    th_ref = _mi_vec3_to_np(srt.utils.theta_hat(mi.Float(theta_np), mi.Float(phi_np)))
    np.testing.assert_allclose(th_rs.cpu().numpy(), th_ref, atol=1e-6)

    ph_rs = phi_hat(phi_t)
    ph_ref = _mi_vec3_to_np(srt.utils.phi_hat(mi.Float(phi_np)))
    np.testing.assert_allclose(ph_rs.cpu().numpy(), ph_ref, atol=1e-6)

    # theta_phi_from_unit_vec (including poles)
    poles = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]], dtype=np.float32)
    vecs_np = np.vstack([r_ref, poles])
    vecs_t = torch.tensor(vecs_np, device=device)
    th_out, ph_out = theta_phi_from_unit_vec(vecs_t)
    th_ref2, ph_ref2 = srt.utils.theta_phi_from_unit_vec(mi.Vector3f(vecs_np.T))
    np.testing.assert_allclose(th_out.cpu().numpy(), th_ref2.numpy(), atol=1e-5)
    np.testing.assert_allclose(ph_out.cpu().numpy(), ph_ref2.numpy(), atol=1e-5)

    # rotation_matrix & rotate
    rm_rs = rotation_matrix(angles_t)
    rm_ref = _mi_mat_to_np(srt.utils.rotation_matrix(mi.Point3f(angles_np.T)))
    np.testing.assert_allclose(rm_rs.cpu().numpy(), rm_ref, atol=1e-6)

    rot_v = rotate(r_rs, angles_t)
    rot_v_expected = np.einsum("nij,nj->ni", rm_ref, r_ref)
    np.testing.assert_allclose(rot_v.cpu().numpy(), rot_v_expected, atol=1e-5)

    # Rodrigues rotation
    axis = normalize(torch.tensor(rng.normal(size=(n, 3)).astype(np.float32), device=device))
    rot_rod_rs = rotate_vector_around_axis(r_rs, axis, theta_t)
    rot_rod_ref = _mi_vec3_to_np(
        srt.utils.rotate_vector_around_axis(
            mi.Vector3f(r_ref.T), mi.Vector3f(axis.cpu().numpy().T), mi.Float(theta_np)
        )
    )
    np.testing.assert_allclose(rot_rod_rs.cpu().numpy(), rot_rod_ref, atol=1e-5)

    # Reflection & projection & component_transform
    refl_rs = reflection_direction(r_rs, axis)
    refl_ref = _mi_vec3_to_np(
        srt.utils.vector_plane_reflection(
            mi.Vector3f(r_ref.T),
            mi.Vector3f(axis.cpu().numpy().T),
            mi.Bool(np.ones(n, dtype=bool)),
        )
    )
    np.testing.assert_allclose(refl_rs.cpu().numpy(), refl_ref, atol=1e-5)
    np.testing.assert_allclose(
        vector_plane_reflection(r_rs, axis).cpu().numpy(), refl_ref, atol=1e-5
    )

    p_np = rng.normal(size=(n, 3)).astype(np.float32)
    v_np = rng.normal(size=(n, 3)).astype(np.float32)
    p_refl_rs = point_plane_reflection(
        torch.tensor(p_np, device=device), axis, torch.tensor(v_np, device=device)
    )
    p_refl_ref = _mi_vec3_to_np(
        srt.utils.point_plane_reflection(
            mi.Point3f(p_np.T),
            mi.Vector3f(axis.cpu().numpy().T),
            mi.Point3f(v_np.T),
            mi.Bool(np.ones(n, dtype=bool)),
        )
    )
    np.testing.assert_allclose(p_refl_rs.cpu().numpy(), p_refl_ref, atol=1e-5)

    proj = project_onto_plane(r_rs, axis)
    np.testing.assert_allclose(dot(proj, axis).cpu().numpy(), 0.0, atol=1e-5)

    ct = component_transform(th_rs, ph_rs, th_rs, ph_rs)
    np.testing.assert_allclose(
        ct.cpu().numpy(), np.broadcast_to(np.eye(2, dtype=np.float32), (n, 2, 2)), atol=1e-5
    )

    # cross / dot / look_at_orientation
    np.testing.assert_allclose(
        dot(cross(th_rs, ph_rs), r_rs).cpu().numpy(), np.ones(n, dtype=np.float32), atol=1e-5
    )
    pos = torch.tensor([1.0, 2.0, 3.0], device=device)
    tgt = torch.tensor([4.0, -1.0, 5.0], device=device)
    la_rs = look_at_orientation(pos, tgt)
    la_ref = srt.utils.look_at_orientation(
        mi.Point3f(1.0, 2.0, 3.0), mi.Point3f(4.0, -1.0, 5.0)
    ).numpy().reshape(3)
    np.testing.assert_allclose(la_rs.cpu().numpy(), la_ref, atol=1e-6)


@pytest.mark.parametrize("device", DEVICES)
def test_electromagnetics_parity(device):
    rng = np.random.default_rng(7)
    n = 32
    eta_r_np = rng.uniform(1.5, 10.0, size=n).astype(np.float32)
    sigma_np = rng.uniform(1e-4, 1.0, size=n).astype(np.float32)
    omega_np = np.full(n, 2.0 * np.pi * 3.5e9, dtype=np.float32)
    cos_theta_np = rng.uniform(0.05, 1.0, size=n).astype(np.float32)
    d_np = rng.uniform(0.02, 0.3, size=n).astype(np.float32)
    wl_np = np.full(n, rt_const.SPEED_OF_LIGHT / 3.5e9, dtype=np.float32)

    eta_rs = complex_relative_permittivity(
        torch.tensor(eta_r_np, device=device),
        torch.tensor(sigma_np, device=device),
        torch.tensor(omega_np, device=device),
    )
    eta_mi = srt.utils.complex_relative_permittivity(
        mi.Float(eta_r_np), mi.Float(sigma_np), mi.Float(omega_np)
    )
    np.testing.assert_allclose(eta_rs.cpu().numpy(), _mi_cpx_to_np(eta_mi), rtol=1e-5, atol=1e-6)

    cos_t = torch.tensor(cos_theta_np, device=device)
    r_te_rs, r_tm_rs = fresnel_reflection_coefficients_simplified(cos_t, eta_rs)
    r_te_mi, r_tm_mi = srt.utils.fresnel_reflection_coefficients_simplified(
        mi.Float(cos_theta_np), eta_mi
    )
    np.testing.assert_allclose(r_te_rs.cpu().numpy(), _mi_cpx_to_np(r_te_mi), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(r_tm_rs.cpu().numpy(), _mi_cpx_to_np(r_tm_mi), rtol=1e-5, atol=1e-6)

    # Transmission & Snell angles sanity
    s1, c1, s2, c2 = fresnel_sin_cos_angles(cos_t, eta_rs)
    np.testing.assert_allclose((s1**2 + c1**2).cpu().numpy(), 1.0, atol=1e-5)
    np.testing.assert_allclose((s2**2 + c2**2).cpu().numpy(), 1.0 + 0j, atol=1e-5)
    t_te, t_tm = fresnel_transmission_coefficients_simplified(cos_t, eta_rs)
    np.testing.assert_allclose(t_te.cpu().numpy(), (1.0 + r_te_rs).cpu().numpy(), atol=1e-5)
    assert t_tm.shape == (n,)

    # Single-layer slab ITU-R P.2040-4
    d_t = torch.tensor(d_np, device=device)
    wl_t = torch.tensor(wl_np, device=device)
    slab_rs = itu_coefficients_single_layer_slab(cos_t, eta_rs, d_t, wl_t)
    slab_mi = srt.utils.itu_coefficients_single_layer_slab(
        mi.Float(cos_theta_np), eta_mi, mi.Float(d_np), mi.Float(wl_np)
    )
    for a, b in zip(slab_rs, slab_mi):
        np.testing.assert_allclose(a.cpu().numpy(), _mi_cpx_to_np(b), rtol=1e-4, atol=1e-4)
    thin_rs = itu_coefficients_thin_sheet(cos_t, eta_rs, d_t, wl_t)
    np.testing.assert_allclose(thin_rs[0].cpu().numpy(), slab_rs[0].cpu().numpy(), atol=1e-6)

    # Fresnel integral, f_utd, cot_times_f_utd
    x_np = np.concatenate(
        [np.array([-5.0, -1.0, 0.0, 1e-4, 0.5, 3.99, 4.01, 10.0]), rng.uniform(0.01, 12.0, size=24)]
    ).astype(np.float32)
    x_t = torch.tensor(x_np, device=device)
    fr_rs = fresnel(x_t)
    fr_mi = srt.utils.fresnel(mi.Float(x_np))
    np.testing.assert_allclose(fr_rs.cpu().numpy(), _mi_cpx_to_np(fr_mi), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(fresnel_integral(x_t).cpu().numpy(), fr_rs.cpu().numpy(), atol=1e-7)

    x_pos_np = np.logspace(-4, 1.5, 40).astype(np.float32)
    x_pos_t = torch.tensor(x_pos_np, device=device)
    utd_rs = f_utd(x_pos_t)
    utd_mi = srt.utils.f_utd(mi.Float(x_pos_np))
    np.testing.assert_allclose(utd_rs.cpu().numpy(), _mi_cpx_to_np(utd_mi), rtol=1e-5, atol=1e-5)

    psi_np = np.linspace(0.0, np.pi - 0.1, 40).astype(np.float32)
    n_wedge = np.full(40, 1.5, dtype=np.float32)
    kl_np = np.full(40, 10.0, dtype=np.float32)
    x_cot_np = (2.0 * kl_np * np.sin(psi_np) ** 2).astype(np.float32)
    cot_rs = cot_times_f_utd(
        torch.tensor(psi_np, device=device),
        torch.tensor(x_cot_np, device=device),
        torch.tensor(n_wedge, device=device),
        torch.tensor(kl_np, device=device),
    )
    cot_mi = srt.utils.cot_times_f_utd(
        mi.Float(psi_np), mi.Float(x_cot_np), mi.Float(n_wedge), mi.Float(kl_np)
    )
    np.testing.assert_allclose(cot_rs.cpu().numpy(), _mi_cpx_to_np(cot_mi), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("device", DEVICES)
def test_jones_parity(device):
    rng = np.random.default_rng(123)
    n = 32
    k_np = rng.normal(size=(n, 3)).astype(np.float32)
    k_np /= np.linalg.norm(k_np, axis=-1, keepdims=True)
    k_np[0] = [0.0, 0.0, 1.0]
    k_np[1] = [0.0, 0.0, -1.0]
    k_t = torch.tensor(k_np, device=device)

    # implicit_basis_vector
    ib_rs = implicit_basis_vector(k_t)
    ib_mi = _mi_vec3_to_np(srt.utils.implicit_basis_vector(mi.Vector3f(k_np.T)))
    np.testing.assert_allclose(ib_rs.cpu().numpy(), ib_mi, atol=1e-5)

    # transverse_basis_from_normal
    nrm_np = np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (n, 1))
    tb_rs = transverse_basis_from_normal(k_t, torch.tensor(nrm_np, device=device))
    tb_mi = _mi_vec3_to_np(
        srt.utils.transverse_basis_from_normal(mi.Vector3f(k_np.T), mi.Vector3f(nrm_np.T))
    )
    np.testing.assert_allclose(tb_rs.cpu().numpy(), tb_mi, atol=1e-5)

    # jones_matrix_rotator & flip_forward & to_world_jones_rotator
    rot_rs = jones_matrix_rotator(k_t, ib_rs, tb_rs)
    rot_mi = _mi_mat_to_np(
        srt.utils.jones_matrix_rotator(
            mi.Vector3f(k_np.T), mi.Vector3f(ib_mi.T), mi.Vector3f(tb_mi.T)
        )
    )
    np.testing.assert_allclose(rot_rs.cpu().numpy(), rot_mi, atol=1e-5)
    np.testing.assert_allclose(
        rotation_between_bases(k_t, ib_rs, tb_rs).cpu().numpy(), rot_mi, atol=1e-5
    )

    flip_rs = jones_matrix_rotator_flip_forward(k_t)
    flip_mi = _mi_mat_to_np(srt.utils.jones_matrix_rotator_flip_forward(mi.Vector3f(k_np.T)))
    np.testing.assert_allclose(flip_rs.cpu().numpy(), flip_mi, atol=1e-5)

    angles_np = rng.uniform(-np.pi, np.pi, size=(n, 3)).astype(np.float32)
    to_world_t = rotation_matrix(torch.tensor(angles_np, device=device))
    to_world_mi = srt.utils.rotation_matrix(mi.Point3f(angles_np.T))

    tw_rot_rs = to_world_jones_rotator(to_world_t, k_t)
    tw_rot_mi = _mi_mat_to_np(srt.utils.to_world_jones_rotator(to_world_mi, mi.Vector3f(k_np.T)))
    np.testing.assert_allclose(tw_rot_rs.cpu().numpy(), tw_rot_mi, atol=1e-5)

    # jones_to_world / world_to_jones round-trip
    j_local = torch.complex(
        torch.tensor(rng.normal(size=(n, 2)).astype(np.float32), device=device),
        torch.tensor(rng.normal(size=(n, 2)).astype(np.float32), device=device),
    )
    j_world = jones_to_world(j_local, to_world_t, k_t)
    j_back = world_to_jones(j_world, to_world_t, k_t)
    np.testing.assert_allclose(j_back.cpu().numpy(), j_local.cpu().numpy(), atol=1e-5)

    # jones_matrix_to_world_implicit
    k_out_np = k_np.copy()
    k_out_np[:, 2] *= -1.0
    c1_np = (rng.normal(size=n) + 1j * rng.normal(size=n)).astype(np.complex64)
    c2_np = (rng.normal(size=n) + 1j * rng.normal(size=n)).astype(np.complex64)
    m_rs = jones_matrix_to_world_implicit(
        torch.tensor(c1_np, device=device),
        torch.tensor(c2_np, device=device),
        to_world_t,
        k_t,
        torch.tensor(k_out_np, device=device),
    )
    m_mi = _mi_mat_to_np(
        srt.utils.jones_matrix_to_world_implicit(
            mi.Complex2f(c1_np.real, c1_np.imag),
            mi.Complex2f(c2_np.real, c2_np.imag),
            to_world_mi,
            mi.Vector3f(k_np.T),
            mi.Vector3f(k_out_np.T),
        )
    )
    np.testing.assert_allclose(m_rs.cpu().numpy(), m_mi, atol=1e-5)

    # jones_vec_dot
    u_np = rng.normal(size=(n, 4)).astype(np.float32)
    v_np = rng.normal(size=(n, 4)).astype(np.float32)
    jd_rs = jones_vec_dot(torch.tensor(u_np, device=device), torch.tensor(v_np, device=device))
    jd_mi = srt.utils.jones_vec_dot(mi.Vector4f(u_np.T), mi.Vector4f(v_np.T))
    np.testing.assert_allclose(jd_rs.cpu().numpy(), _mi_cpx_to_np(jd_mi), atol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_fibonacci_lattice_parity(device):
    for num_points in (1, 10, 256):
        pts_2d = fibonacci_lattice_2d(num_points, dtype=torch.float32, device=device)
        ref_2d = srt.utils.fibonacci_lattice(num_points)
        np.testing.assert_allclose(pts_2d.cpu().numpy(), ref_2d.numpy().T, atol=1e-6)

        pts_3d = fibonacci_lattice(num_points, dtype=torch.float32, device=device)
        ref_3d = _mi_vec3_to_np(mi.warp.square_to_uniform_sphere(ref_2d))
        assert pts_3d.shape == (num_points, 3)
        np.testing.assert_allclose(pts_3d.cpu().numpy(), ref_3d, atol=1e-6)
        norms = torch.linalg.norm(pts_3d, dim=-1).cpu().numpy()
        np.testing.assert_allclose(norms, 1.0, atol=1e-6)


@pytest.mark.parametrize("device", DEVICES)
def test_hashing_parity(device):
    # FNV-1a exact bit parity with Sionna
    vals = np.array([0, 1, 42, 123456, 0xDEADBEEF], dtype=np.uint32)
    h_rs = hash_fnv1a(torch.tensor(vals.view(np.int32), device=device)).cpu().numpy().view(np.uint64)
    h_mi = srt.utils.hash_fnv1a(mi.UInt32(vals)).numpy()
    np.testing.assert_array_equal(h_rs, h_mi)

    # PlaneHasher & EdgeHasher exact bit parity
    n_np = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0], [0.6, 0.8, 0.0]], dtype=np.float32)
    p_np = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 3.0], [1.0, -1.0, 2.0]], dtype=np.float32)
    ph_rs = PlaneHasher()(torch.tensor(n_np, device=device), torch.tensor(p_np, device=device))
    ph_mi = srt.utils.PlaneHasher()(mi.Normal3f(n_np.T), mi.Point3f(p_np.T))
    np.testing.assert_array_equal(ph_rs.cpu().numpy().view(np.uint64), ph_mi.numpy())
    # Same plane with opposite normal must hash identically
    assert int(ph_rs[0].item()) == int(ph_rs[1].item())

    p1_np = np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]], dtype=np.float32)
    p2_np = np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]], dtype=np.float32)
    eh_rs = EdgeHasher()(torch.tensor(p1_np, device=device), torch.tensor(p2_np, device=device))
    eh_mi = srt.utils.EdgeHasher()(mi.Point3f(p1_np.T), mi.Point3f(p2_np.T))
    np.testing.assert_array_equal(eh_rs.cpu().numpy().view(np.uint64), eh_mi.numpy())
    assert int(eh_rs[0].item()) == int(eh_rs[1].item())

    # Deterministic path hash
    prims = torch.tensor([[1, 2, 3], [1, 2, 3], [1, 2, 4]], dtype=torch.int32, device=device)
    hp = hash_path(prims)
    assert int(hp[0].item()) == int(hp[1].item())
    assert int(hp[0].item()) != int(hp[2].item())


def test_meshes_ply_and_obj_and_transform(tmp_path):
    # 1. Load a real Sionna binary PLY mesh and verify against Mitsuba's mesh loader
    ply_path = (
        Path(__file__).parents[2].parent
        / "refCode"
        / "sionna-rt"
        / "src"
        / "sionna"
        / "rt"
        / "scenes"
        / "simple_reflector"
        / "meshes"
        / "reflector.ply"
    )
    verts, faces = load_mesh(str(ply_path))
    mi_mesh = srt.utils.load_mesh(str(ply_path), flip_normals=False)
    mi_verts = np.asarray(mi_mesh.vertex_positions_buffer().numpy(), dtype=np.float32).reshape(-1, 3)
    mi_faces = np.asarray(mi_mesh.faces_buffer().numpy(), dtype=np.int32).reshape(-1, 3)
    assert verts.dtype == np.float32 and faces.dtype == np.int32
    np.testing.assert_allclose(verts, mi_verts, atol=1e-6)
    np.testing.assert_array_equal(faces, mi_faces)

    # 2. Test transform_mesh parity with Sionna RT
    t = (1.5, -2.0, 0.5)
    r = (0.3, -0.4, 0.2)
    s = (2.0, 0.5, 1.5)
    verts_tx = transform_mesh(verts, translation=t, rotation=r, scale=s)
    srt.utils.transform_mesh(mi_mesh, translation=t, rotation=r, scale=s)
    mi_verts_tx = np.asarray(
        mi_mesh.vertex_positions_buffer().numpy(), dtype=np.float32
    ).reshape(-1, 3)
    np.testing.assert_allclose(verts_tx, mi_verts_tx, atol=1e-5)

    # 3. Test ASCII PLY with quad fan-triangulation
    ascii_ply = tmp_path / "quad.ply"
    ascii_ply.write_text(
        "ply\n"
        "format ascii 1.0\n"
        "element vertex 4\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "element face 1\n"
        "property list uchar int vertex_indices\n"
        "end_header\n"
        "0 0 0\n1 0 0\n1 1 0\n0 1 0\n"
        "4 0 1 2 3\n",
        encoding="utf-8",
    )
    v_a, f_a = load_mesh(str(ascii_ply))
    assert v_a.shape == (4, 3) and f_a.shape == (2, 3)
    np.testing.assert_array_equal(f_a, np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32))

    # 4. Test OBJ with v/vt/vn and quad
    obj_file = tmp_path / "quad.obj"
    obj_file.write_text(
        "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\n"
        "f 1/1/1 2/2/1 3/3/1 4/4/1\n",
        encoding="utf-8",
    )
    v_o, f_o = load_mesh(str(obj_file))
    np.testing.assert_allclose(v_o, v_a)
    np.testing.assert_array_equal(f_o, f_a)

    # 5. dbm_to_watt / watt_to_dbm round-trip
    p_dbm = torch.tensor([0.0, 30.0, 44.0])
    np.testing.assert_allclose(
        dbm_to_watt(p_dbm).numpy(), srt.utils.dbm_to_watt(mi.Float([0.0, 30.0, 44.0])).numpy(), rtol=1e-5
    )
    np.testing.assert_allclose(watt_to_dbm(dbm_to_watt(p_dbm)).numpy(), p_dbm.numpy(), atol=1e-5)
