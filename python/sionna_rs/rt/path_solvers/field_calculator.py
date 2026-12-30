"""Differentiable vectorized PyTorch EM field calculator for ray-traced paths.

Follows `FieldCalculator` in Sionna RT 2.2.1's
`sionna/rt/path_solvers/field_calculator.py`.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor

from sionna_rs.rt.antenna_pattern import antenna_pattern_to_world_implicit
from sionna_rs.rt.constants import (
    PI,
    SPEED_OF_LIGHT,
    InteractionType,
)
from sionna_rs.rt.path_solvers.paths import Paths
from sionna_rs.rt.radio_materials.diffraction import diffraction_matrix
from sionna_rs.rt.radio_materials.radio_material import (
    RadioMaterial,
    complex_relative_permittivity,
    eval_reflection_batched,
)
from sionna_rs.rt.utils.geometry import (
    rotation_matrix,
    theta_phi_from_unit_vec,
)
from sionna_rs.rt.utils.jones import jones_vec_dot


def _scene_requires_grad(scene) -> bool:
    """Return True if any scene radio material or device parameter requires grad."""
    if not torch.is_grad_enabled():
        return False
    for mat in scene.radio_materials.values():
        for attr in ("_eta_r", "_sigma", "_s", "_kx", "_d"):
            t = getattr(mat, attr, None)
            if isinstance(t, torch.Tensor) and t.requires_grad:
                return True
    for dev_map in (scene.transmitters, scene.receivers):
        for d in dev_map.values():
            if d.position.requires_grad or d.orientation.requires_grad or d.velocity.requires_grad:
                return True
    return False


def _interaction_speed(scene, objects, interactions, directions: Tensor) -> Tensor:
    """Sum v · (k_out - k_in) over each path's moving surfaces, in m/s."""
    # Reuse the CPU geometry indices collected for the material lookup.
    # Object IDs need not be dense, and several objects can share a material.
    active = interactions != int(InteractionType.NONE)
    ids, inverse = np.unique(objects[active], return_inverse=True)
    if not len(ids):
        return directions.new_zeros(directions.shape[0])
    names = scene.object_id_to_name
    velocities = [scene.get(names[int(i)]).velocity.to(directions) for i in ids]
    # Inactive segments use the last, stationary entry.
    index = np.full(objects.shape, len(ids), dtype=np.int64)
    index[active] = inverse
    table = torch.stack([*velocities, directions.new_zeros(3)])
    velocity = table[torch.as_tensor(index, device=directions.device)]
    return (velocity * directions.diff(dim=1)).sum(dim=(1, 2))


def compute_fields(
    scene,
    traced: dict[str, Tensor],
    *,
    tx_list=None,
    rx_list=None,
    tx_array=None,
    synthetic_array: bool = True,
    num_samples: int = 100_000,
) -> Paths:
    """Compute differentiable complex path gains, delays, angles, and Doppler shifts.

    The TX and RX lists must follow the axes of the traced tensors. Omitted
    lists and arrays use the scene defaults for dense solves.
    Fully vectorized over all valid paths across `(num_rx, num_tx, num_paths)`.
    For small path counts (`<= 256`) on CUDA without active autograd, evaluates
    the field math on CPU and transfers the packed outputs back to `scene.device`
    in one shot to avoid eager CUDA small-kernel launch overhead.
    """
    dtype = scene.dtype
    out_device = scene.device
    valid_raw = traced["valid"]
    n_valid = int(valid_raw.sum().item())
    # For small path counts on CUDA, evaluate the small-tensor field math on CPU
    # and move results back in one shot. `.to("cpu")` / `.to(out_device)` preserves
    # full PyTorch autograd through material and device parameters while avoiding
    # ~200 tiny eager CUDA kernel launches.
    use_cpu_fast = out_device.type == "cuda" and n_valid <= 256
    device = torch.device("cpu") if use_cpu_fast else out_device
    wavelength = scene.wavelength
    frequency = scene.frequency

    if tx_list is None:
        tx_list = list(scene.transmitters.values())
    if rx_list is None:
        rx_list = list(scene.receivers.values())
    if tx_array is None:
        tx_array = scene.tx_array
    num_tx = len(tx_list)
    num_rx = len(rx_list)

    rx_array = scene.rx_array
    num_tx_ant = tx_array.num_ant
    num_rx_ant = rx_array.num_ant
    num_tx_pol = len(tx_array.antenna_pattern.patterns)
    num_rx_pol = len(rx_array.antenna_pattern.patterns)

    vertices = traced["vertices"].to(dtype=dtype, device=device)  # [R, T, D, P, 3]
    normals = traced["normals"].to(dtype=dtype, device=device)    # [R, T, D, P, 3]
    objects = traced["objects"].to(device=device)                 # [R, T, D, P]
    interactions = traced["interactions"].to(device=device)       # [R, T, D, P]
    valid = valid_raw.to(device=device)                           # [R, T, P]

    max_depth = vertices.shape[2]
    num_paths = vertices.shape[3]

    a_real = torch.zeros((num_rx, num_rx_ant, num_tx, num_tx_ant, num_paths), dtype=dtype, device=device)
    a_imag = torch.zeros_like(a_real)
    tau = torch.zeros((num_rx, num_tx, num_paths), dtype=dtype, device=device)
    theta_t = torch.zeros((num_rx, num_tx, num_paths), dtype=dtype, device=device)
    phi_t = torch.zeros((num_rx, num_tx, num_paths), dtype=dtype, device=device)
    theta_r = torch.zeros((num_rx, num_tx, num_paths), dtype=dtype, device=device)
    phi_r = torch.zeros((num_rx, num_tx, num_paths), dtype=dtype, device=device)
    doppler = torch.zeros((num_rx, num_tx, num_paths), dtype=dtype, device=device)

    r_idx, t_idx, p_idx = torch.nonzero(valid, as_tuple=True)
    if num_paths == 0 or n_valid == 0:
        return Paths(
            a=(a_real.to(out_device), a_imag.to(out_device)),
            tau=tau.to(out_device),
            theta_t=theta_t.to(out_device),
            phi_t=phi_t.to(out_device),
            theta_r=theta_r.to(out_device),
            phi_r=phi_r.to(out_device),
            interactions=interactions.to(out_device),
            vertices=vertices.to(out_device),
            objects=objects.to(out_device),
            valid=valid.to(out_device),
            doppler=doppler.to(out_device),
            synthetic_array=synthetic_array,
        )

    tx_pos = torch.stack([tx.position.to(dtype=dtype, device=device) for tx in tx_list], dim=0)  # [T, 3]
    rx_pos = torch.stack([rx.position.to(dtype=dtype, device=device) for rx in rx_list], dim=0)  # [R, 3]
    tx_vel = torch.stack([tx.velocity.to(dtype=dtype, device=device) for tx in tx_list], dim=0)  # [T, 3]
    rx_vel = torch.stack([rx.velocity.to(dtype=dtype, device=device) for rx in rx_list], dim=0)  # [R, 3]
    tx_rot = torch.stack([rotation_matrix(tx.orientation.to(dtype=dtype, device=device)) for tx in tx_list], dim=0)  # [T, 3, 3]
    rx_rot = torch.stack([rotation_matrix(rx.orientation.to(dtype=dtype, device=device)) for rx in rx_list], dim=0)  # [R, 3, 3]

    _ = scene.bvh
    mat_by_obj = scene._material_per_object

    solid_angle = 4.0 * PI / float(max(num_samples, 1))
    k0 = 2.0 * PI / wavelength

    # Gather active path geometry: [N, D, ...]
    v_act = vertices[r_idx, t_idx, :, p_idx]          # [N, D, 3]
    n_act = normals[r_idx, t_idx, :, p_idx]           # [N, D, 3]
    o_act = objects[r_idx, t_idx, :, p_idx]           # [N, D]
    i_act = interactions[r_idx, t_idx, :, p_idx]      # [N, D]

    p_tx = tx_pos[t_idx]  # [N, 3]
    p_rx = rx_pos[r_idx]  # [N, 3]

    # Build vertex sequence [N, D + 2, 3]:
    # [tx, bounce_0, ..., bounce_{b-1}, rx, rx, ...]
    active_b = i_act != int(InteractionType.NONE)  # [N, D]
    num_bounces = active_b.sum(dim=1)              # [N]

    if max_depth > 0:
        b_pts = torch.where(active_b.unsqueeze(-1), v_act, p_rx.unsqueeze(1))
        pts = torch.cat([p_tx.unsqueeze(1), b_pts, p_rx.unsqueeze(1)], dim=1)  # [N, D+2, 3]
    else:
        pts = torch.stack([p_tx, p_rx], dim=1)  # [N, 2, 3]

    seg_vecs = pts[:, 1:, :] - pts[:, :-1, :]  # [N, D+1, 3]
    # Segment d is active iff d <= num_bounces
    seg_idx_grid = torch.arange(max_depth + 1, device=device).unsqueeze(0)  # [1, D+1]
    seg_active = seg_idx_grid <= num_bounces.unsqueeze(1)                   # [N, D+1]
    raw_lens = torch.linalg.norm(seg_vecs, dim=-1)                          # [N, D+1]
    seg_lens = torch.where(seg_active, raw_lens.clamp_min(1e-9), torch.zeros_like(raw_lens))
    seg_dirs = seg_vecs / raw_lens.clamp_min(1e-9).unsqueeze(-1)            # [N, D+1, 3]

    arange_n = torch.arange(n_valid, device=device)
    k_t = seg_dirs[:, 0, :]                      # [N, 3]
    k_r = -seg_dirs[arange_n, num_bounces, :]    # [N, 3]

    th_t, ph_t = theta_phi_from_unit_vec(k_t)
    th_r, ph_r = theta_phi_from_unit_vec(k_r)
    total_dist = seg_lens.sum(dim=1)             # [N]
    dop_act = (
        (tx_vel[t_idx] * k_t).sum(dim=-1) + (rx_vel[r_idx] * k_r).sum(dim=-1)
    ) / wavelength

    theta_t[r_idx, t_idx, p_idx] = th_t
    phi_t[r_idx, t_idx, p_idx] = ph_t
    theta_r[r_idx, t_idx, p_idx] = th_r
    phi_r[r_idx, t_idx, p_idx] = ph_r
    tau[r_idx, t_idx, p_idx] = total_dist / SPEED_OF_LIGHT

    # Batched TX & RX antenna patterns in world implicit 4D real Jones basis:
    # c_t_pols: list of [N, 4], c_r_pols: list of [N, 4]
    rot_t = tx_rot[t_idx]  # [N, 3, 3]
    rot_r = rx_rot[r_idx]  # [N, 3, 3]
    c_t_pols = [
        antenna_pattern_to_world_implicit(
            tx_array.antenna_pattern[pol], rot_t, k_t, direction="out"
        )
        for pol in range(num_tx_pol)
    ]
    c_r_pols = [
        antenna_pattern_to_world_implicit(
            rx_array.antenna_pattern[pol], rot_r, k_r, direction="in"
        )
        for pol in range(num_rx_pol)
    ]

    # Propagate each TX polarization's Jones vector through all bounce depths in batch.
    # Pre-evaluate ALL standard RadioMaterial specular bounces across all depths and
    # materials in ONE batched call (eliminates O(depths * materials) small-kernel overhead).
    e_rx_pols = [e.clone() for e in c_t_pols]
    if max_depth > 0:
        if "wedge_nn" in traced:
            wedge_nn = traced["wedge_nn"].to(vertices)[r_idx, t_idx, p_idx]
            wedge_edge = traced["wedge_edge"].to(vertices)[r_idx, t_idx, p_idx]
            # At most one wedge per path. Each range includes all legs on
            # that side of the wedge, including a possible specular bounce.
            wedge = i_act == int(InteractionType.DIFFRACTION)
            diffracted = wedge.any(1)
            depth = wedge.long().argmax(1)
            before = seg_idx_grid <= depth[:, None]
            s_prime = (seg_lens * before).sum(1)
            s = (seg_lens * ~before).sum(1)
        i_act_cpu = i_act.detach().cpu().numpy()
        o_act_cpu = o_act.detach().cpu().numpy()
        dop_act = dop_act + _interaction_speed(scene, o_act_cpu, i_act_cpu, seg_dirs) / wavelength

        # Collect all standard RadioMaterial specular bounces across every depth.
        spec_n_idx: list[int] = []
        spec_d_idx: list[int] = []
        spec_mat_idx: list[int] = []
        uniq_mats: list[RadioMaterial] = []
        mat_to_u: dict[int, int] = {}
        per_depth_spec_slice: list[tuple[int, int]] = []
        per_depth_other: list[dict[tuple[int, int], tuple[object, list[int]]]] = []

        for d in range(max_depth):
            i_d = i_act_cpu[:, d]
            o_d = o_act_cpu[:, d]
            start_s = len(spec_n_idx)
            other_groups: dict[tuple[int, int], tuple[object, list[int]]] = {}
            for idx_n in range(n_valid):
                ity = int(i_d[idx_n])
                if ity == int(InteractionType.NONE):
                    continue
                mat = mat_by_obj[int(o_d[idx_n])]
                if ity == int(InteractionType.SPECULAR) and isinstance(mat, RadioMaterial):
                    mid = id(mat)
                    u = mat_to_u.get(mid)
                    if u is None:
                        u = len(uniq_mats)
                        mat_to_u[mid] = u
                        uniq_mats.append(mat)
                    spec_n_idx.append(idx_n)
                    spec_d_idx.append(d)
                    spec_mat_idx.append(u)
                else:
                    key = (ity, id(mat))
                    if key not in other_groups:
                        other_groups[key] = (mat, [idx_n])
                    else:
                        other_groups[key][1].append(idx_n)
            per_depth_spec_slice.append((start_s, len(spec_n_idx)))
            per_depth_other.append(other_groups)

        # Single fused Fresnel reflection evaluation across all depths & materials.
        all_spec_j: Tensor | None = None
        if spec_n_idx:
            sn_t = torch.tensor(spec_n_idx, dtype=torch.long, device=device)
            sd_t = torch.tensor(spec_d_idx, dtype=torch.long, device=device)
            sm_t = torch.tensor(spec_mat_idx, dtype=torch.long, device=device)
            omega = 2.0 * PI * float(frequency)
            eta_list = []
            for m in uniq_mats:
                if m._frequency_update_callback is not None:
                    m.frequency_update(frequency)
                eta_list.append(
                    complex_relative_permittivity(
                        m._eta_r.to(dtype=dtype, device=device),
                        m._sigma.to(dtype=dtype, device=device),
                        omega,
                    )
                )
            eta_u = torch.stack(eta_list, dim=0)
            d_u = torch.stack([m._d.to(dtype=dtype, device=device) for m in uniq_mats], dim=0)
            s_u = torch.stack([m._s.to(dtype=dtype, device=device) for m in uniq_mats], dim=0)
            all_spec_j = eval_reflection_batched(
                seg_dirs[sn_t, sd_t, :],
                n_act[sn_t, sd_t, :],
                eta_u[sm_t],
                d_u[sm_t],
                s_u[sm_t],
                wavelength,
            )

        for d in range(max_depth):
            s0, s1 = per_depth_spec_slice[d]
            if s1 > s0 and all_spec_j is not None:
                sub = torch.tensor(spec_n_idx[s0:s1], dtype=torch.long, device=device)
                j_mat = all_spec_j[s0:s1]
                for tp in range(num_tx_pol):
                    e_rx_pols[tp] = _scatter_matmul(e_rx_pols[tp], sub, j_mat)

            for (ity, _mat_id), (mat, idx_list) in per_depth_other[d].items():
                sub = torch.tensor(idx_list, dtype=torch.long, device=device)
                k_i_sub = seg_dirs[sub, d, :]
                k_s_sub = seg_dirs[sub, d + 1, :]
                n_sub = n_act[sub, d, :]

                if mat is None:
                    # An unassigned surface blocks rays but returns no field.
                    for tp in range(num_tx_pol):
                        e_rx_pols[tp] = e_rx_pols[tp].index_fill(0, sub, 0.)
                elif ity == int(InteractionType.SPECULAR):
                    j_mat = mat.eval_reflection(k_i_sub, n_sub, frequency=frequency).to(
                        dtype=dtype, device=device
                    )
                    for tp in range(num_tx_pol):
                        e_rx_pols[tp] = _scatter_matmul(e_rx_pols[tp], sub, j_mat)
                elif ity == int(InteractionType.DIFFRACTION):
                    j_mat = diffraction_matrix(
                        mat, k_i_sub, k_s_sub, n_sub, wedge_nn[sub], wedge_edge[sub],
                        s_prime[sub], s[sub], frequency,
                    )
                    for tp in range(num_tx_pol):
                        e_rx_pols[tp] = _scatter_matmul(e_rx_pols[tp], sub, j_mat)
                elif ity == int(InteractionType.REFRACTION):
                    j_mat = mat.eval_refraction(k_i_sub, n_sub, frequency=frequency).to(
                        dtype=dtype, device=device
                    )
                    for tp in range(num_tx_pol):
                        e_rx_pols[tp] = _scatter_matmul(e_rx_pols[tp], sub, j_mat)
                elif ity == int(InteractionType.DIFFUSE):
                    for tp in range(num_tx_pol):
                        j_mat = mat.eval_diffuse(
                            k_i_sub, k_s_sub, n_sub, e_rx_pols[tp][sub], solid_angle, frequency=frequency
                        ).to(dtype=dtype, device=device)
                        e_rx_pols[tp] = _scatter_matmul(e_rx_pols[tp], sub, j_mat)

    doppler[r_idx, t_idx, p_idx] = dop_act

    # Spreading factor [N]
    is_diffuse = (i_act == int(InteractionType.DIFFUSE)).any(dim=1) if max_depth > 0 else torch.zeros(n_valid, dtype=torch.bool, device=device)
    first_len = seg_lens[:, 0]
    last_len = seg_lens[arange_n, num_bounces]
    spread_spec = wavelength / (4.0 * PI * total_dist)
    spread_diff = wavelength / (4.0 * PI * first_len * last_len)
    spread = torch.where(is_diffuse & (num_bounces >= 1), spread_diff, spread_spec)  # [N]

    if "wedge_nn" in traced:
        utd_range = torch.where(diffracted, s_prime * s * total_dist, 1.).sqrt()
        spread = torch.where(diffracted, wavelength / (4.0 * PI * utd_range), spread)

    # Propagation phase + synthetic array phase offsets: [N, Ra, Ta]
    prop_phase = -k0 * total_dist  # [N]
    if synthetic_array:
        tx_ant_offsets = torch.stack(
            [
                tx_array.rotated_positions(
                    wavelength, tx.orientation.to(dtype=dtype, device=device), expand_patterns=True
                ).to(dtype=dtype, device=device)
                for tx in tx_list
            ],
            dim=0,
        )  # [T, Ta, 3]
        rx_ant_offsets = torch.stack(
            [
                rx_array.rotated_positions(
                    wavelength, rx.orientation.to(dtype=dtype, device=device), expand_patterns=True
                ).to(dtype=dtype, device=device)
                for rx in rx_list
            ],
            dim=0,
        )  # [R, Ra, 3]
        tx_phase = k0 * torch.matmul(tx_ant_offsets[t_idx], k_t.unsqueeze(-1)).squeeze(-1)  # [N, Ta]
        rx_phase = k0 * torch.matmul(rx_ant_offsets[r_idx], k_r.unsqueeze(-1)).squeeze(-1)  # [N, Ra]
        total_phase = (
            prop_phase.unsqueeze(1).unsqueeze(2)
            + rx_phase.unsqueeze(2)
            + tx_phase.unsqueeze(1)
        )  # [N, Ra, Ta]
    else:
        total_phase = prop_phase.unsqueeze(1).unsqueeze(2).expand(n_valid, num_rx_ant, num_tx_ant)

    cos_p = torch.cos(total_phase)
    sin_p = torch.sin(total_phase)

    # Combine polarization dot products: [N, Rp, Tp] -> [N, Ra, Ta]
    pol_re = torch.empty((n_valid, num_rx_pol, num_tx_pol), dtype=dtype, device=device)
    pol_im = torch.empty((n_valid, num_rx_pol, num_tx_pol), dtype=dtype, device=device)
    for rp in range(num_rx_pol):
        for tp in range(num_tx_pol):
            dot_c = jones_vec_dot(c_r_pols[rp], e_rx_pols[tp])
            pol_re[:, rp, tp] = dot_c.real
            pol_im[:, rp, tp] = dot_c.imag

    # Sionna flattens [polarization, physical element] in that order.
    rp_t = torch.arange(num_rx_ant, device=device) // rx_array.array_size
    tp_t = torch.arange(num_tx_ant, device=device) // tx_array.array_size
    dot_re = pol_re[:, rp_t.unsqueeze(1), tp_t.unsqueeze(0)]  # [N, Ra, Ta]
    dot_im = pol_im[:, rp_t.unsqueeze(1), tp_t.unsqueeze(0)]  # [N, Ra, Ta]

    sp_exp = spread.unsqueeze(1).unsqueeze(2)
    val_re = sp_exp * (dot_re * cos_p - dot_im * sin_p)  # [N, Ra, Ta]
    val_im = sp_exp * (dot_re * sin_p + dot_im * cos_p)  # [N, Ra, Ta]

    a_real[r_idx, :, t_idx, :, p_idx] = val_re
    a_imag[r_idx, :, t_idx, :, p_idx] = val_im

    if use_cpu_fast:
        return Paths(
            a=(a_real.to(out_device), a_imag.to(out_device)),
            propagation_phase=prop_phase.to(out_device),
            tau=tau.to(out_device),
            theta_t=theta_t.to(out_device),
            phi_t=phi_t.to(out_device),
            theta_r=theta_r.to(out_device),
            phi_r=phi_r.to(out_device),
            interactions=interactions.to(out_device),
            vertices=vertices.to(out_device),
            objects=objects.to(out_device),
            valid=valid.to(out_device),
            doppler=doppler.to(out_device),
            synthetic_array=synthetic_array,
        )

    return Paths(
        a=(a_real, a_imag),
        propagation_phase=prop_phase,
        tau=tau,
        theta_t=theta_t,
        phi_t=phi_t,
        theta_r=theta_r,
        phi_r=phi_r,
        interactions=interactions,
        vertices=vertices,
        objects=objects,
        valid=valid,
        doppler=doppler,
        synthetic_array=synthetic_array,
    )


def _scatter_matmul(e_all: Tensor, sub: Tensor, j_mat: Tensor) -> Tensor:
    """Out-of-place batched `e_all[sub] = j_mat @ e_all[sub]` preserving autograd."""
    updated = torch.matmul(j_mat, e_all[sub].unsqueeze(-1)).squeeze(-1)
    out = e_all.clone()
    out[sub] = updated
    return out
