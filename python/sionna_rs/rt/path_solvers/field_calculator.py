"""Differentiable PyTorch EM field calculator for ray-traced paths.

Follows `FieldCalculator` in Sionna RT 2.2.1's
`sionna/rt/path_solvers/field_calculator.py`.
"""

from __future__ import annotations

import torch
from torch import Tensor

from sionna_rs.rt.antenna_pattern import antenna_pattern_to_world_implicit
from sionna_rs.rt.constants import (
    PI,
    SPEED_OF_LIGHT,
    InteractionType,
)
from sionna_rs.rt.path_solvers.paths import Paths
from sionna_rs.rt.utils.geometry import (
    normalize,
    rotation_matrix,
    theta_phi_from_unit_vec,
)
from sionna_rs.rt.utils.jones import jones_vec_dot


def compute_fields(
    scene,
    traced: dict[str, Tensor],
    *,
    synthetic_array: bool = True,
    num_samples: int = 100_000,
) -> Paths:
    """Compute differentiable complex path gains, delays, angles, and Doppler shifts.

    Parameters
    ----------
    scene : Scene
        Scene containing transmitters, receivers, antenna arrays, and radio materials.
    traced : dict[str, Tensor]
        Output of `sionna_rs._ops.rt.path_solvers.trace_paths`.
    synthetic_array : bool, default True
        Whether to apply synthetic array phase shifts across TX/RX elements.
    num_samples : int
        Number of rays shot per TX (used for diffuse solid angle `4 * pi / num_samples`).
    """
    dtype = scene.dtype
    device = scene.device
    wavelength = scene.wavelength
    frequency = scene.frequency

    tx_list = list(scene.transmitters.values())
    rx_list = list(scene.receivers.values())
    num_tx = len(tx_list)
    num_rx = len(rx_list)

    tx_array = scene.tx_array
    rx_array = scene.rx_array
    num_tx_ant = tx_array.num_ant
    num_rx_ant = rx_array.num_ant
    num_tx_pol = len(tx_array.antenna_pattern.patterns)
    num_rx_pol = len(rx_array.antenna_pattern.patterns)

    vertices = traced["vertices"].to(dtype=dtype, device=device)  # [R, T, D, P, 3]
    normals = traced["normals"].to(dtype=dtype, device=device)    # [R, T, D, P, 3]
    objects = traced["objects"].to(device=device)                 # [R, T, D, P]
    interactions = traced["interactions"].to(device=device)       # [R, T, D, P]
    valid = traced["valid"].to(device=device)                     # [R, T, P]

    max_depth = vertices.shape[2]
    num_paths = vertices.shape[3]

    if num_paths == 0:
        z_a = torch.zeros((num_rx, num_rx_ant, num_tx, num_tx_ant, 0), dtype=dtype, device=device)
        z_p = torch.zeros((num_rx, num_tx, 0), dtype=dtype, device=device)
        return Paths(
            a=(z_a, z_a.clone()),
            tau=z_p,
            theta_t=z_p.clone(),
            phi_t=z_p.clone(),
            theta_r=z_p.clone(),
            phi_r=z_p.clone(),
            interactions=interactions,
            vertices=vertices,
            objects=objects,
            valid=valid,
            doppler=z_p.clone(),
            synthetic_array=synthetic_array,
        )

    tx_pos = torch.stack([tx.position.to(dtype=dtype, device=device) for tx in tx_list], dim=0)  # [T, 3]
    rx_pos = torch.stack([rx.position.to(dtype=dtype, device=device) for rx in rx_list], dim=0)  # [R, 3]
    tx_vel = torch.stack([tx.velocity.to(dtype=dtype, device=device) for tx in tx_list], dim=0)  # [T, 3]
    rx_vel = torch.stack([rx.velocity.to(dtype=dtype, device=device) for rx in rx_list], dim=0)  # [R, 3]
    tx_rot = torch.stack([rotation_matrix(tx.orientation.to(dtype=dtype, device=device)) for tx in tx_list], dim=0)  # [T, 3, 3]
    rx_rot = torch.stack([rotation_matrix(rx.orientation.to(dtype=dtype, device=device)) for rx in rx_list], dim=0)  # [R, 3, 3]

    # Build object_id -> RadioMaterial mapping from scene's BVH metadata.
    _ = scene.bvh
    mat_by_obj = scene._material_per_object

    a_real = torch.zeros((num_rx, num_rx_ant, num_tx, num_tx_ant, num_paths), dtype=dtype, device=device)
    a_imag = torch.zeros_like(a_real)
    tau = torch.zeros((num_rx, num_tx, num_paths), dtype=dtype, device=device)
    theta_t = torch.zeros((num_rx, num_tx, num_paths), dtype=dtype, device=device)
    phi_t = torch.zeros((num_rx, num_tx, num_paths), dtype=dtype, device=device)
    theta_r = torch.zeros((num_rx, num_tx, num_paths), dtype=dtype, device=device)
    phi_r = torch.zeros((num_rx, num_tx, num_paths), dtype=dtype, device=device)
    doppler = torch.zeros((num_rx, num_tx, num_paths), dtype=dtype, device=device)

    solid_angle = 4.0 * PI / float(max(num_samples, 1))
    k0 = 2.0 * PI / wavelength

    # Precompute rotated antenna element offsets for synthetic array phase shifts.
    # For dual-polarized arrays, each spatial element hosts `num_pol` co-located ports.
    tx_ant_offsets = [
        tx_array.rotated_positions(
            wavelength, tx.orientation.to(dtype=dtype, device=device)
        )
        .to(dtype=dtype, device=device)
        .repeat_interleave(num_tx_pol, dim=0)
        for tx in tx_list
    ]  # each [num_tx_ant, 3]
    rx_ant_offsets = [
        rx_array.rotated_positions(
            wavelength, rx.orientation.to(dtype=dtype, device=device)
        )
        .to(dtype=dtype, device=device)
        .repeat_interleave(num_rx_pol, dim=0)
        for rx in rx_list
    ]  # each [num_rx_ant, 3]

    # Map each antenna element index to its polarization index (0 or 1).
    tx_pol_idx = [i % num_tx_pol for i in range(num_tx_ant)]
    rx_pol_idx = [i % num_rx_pol for i in range(num_rx_ant)]

    for r in range(num_rx):
        for t in range(num_tx):
            for p in range(num_paths):
                if not bool(valid[r, t, p].item()):
                    continue

                # Extract active bounce vertices for this path.
                pts = [tx_pos[t]]
                b_normals = []
                b_objs = []
                b_types = []
                for d in range(max_depth):
                    ity = int(interactions[r, t, d, p].item())
                    if ity == int(InteractionType.NONE):
                        break
                    pts.append(vertices[r, t, d, p])
                    b_normals.append(normals[r, t, d, p])
                    b_objs.append(int(objects[r, t, d, p].item()))
                    b_types.append(ity)
                pts.append(rx_pos[r])

                num_bounces = len(b_types)
                seg_vecs = [pts[i + 1] - pts[i] for i in range(num_bounces + 1)]
                seg_lens = [torch.linalg.norm(v).clamp_min(1e-9) for v in seg_vecs]
                seg_dirs = [v / l for v, l in zip(seg_vecs, seg_lens)]

                k_t = seg_dirs[0]     # unit departure direction from TX
                k_r = -seg_dirs[-1]   # unit arrival direction at RX (pointing from RX toward last vertex)

                th_t, ph_t = theta_phi_from_unit_vec(k_t)
                th_r, ph_r = theta_phi_from_unit_vec(k_r)
                theta_t[r, t, p] = th_t
                phi_t[r, t, p] = ph_t
                theta_r[r, t, p] = th_r
                phi_r[r, t, p] = ph_r

                total_dist = sum(seg_lens)
                tau[r, t, p] = total_dist / SPEED_OF_LIGHT
                doppler[r, t, p] = (
                    torch.dot(tx_vel[t], k_t) + torch.dot(rx_vel[r], k_r)
                ) / wavelength

                # Evaluate TX & RX antenna patterns in world implicit 4D real Jones basis.
                c_t_pols = [
                    antenna_pattern_to_world_implicit(
                        tx_array.antenna_pattern[pol], tx_rot[t], k_t, direction="out"
                    )
                    for pol in range(num_tx_pol)
                ]
                c_r_pols = [
                    antenna_pattern_to_world_implicit(
                        rx_array.antenna_pattern[pol], rx_rot[r], k_r, direction="in"
                    )
                    for pol in range(num_rx_pol)
                ]

                # Propagate each TX polarization's Jones vector through all bounces.
                is_diffuse = any(ity == int(InteractionType.DIFFUSE) for ity in b_types)
                e_rx_pols = []
                for tp in range(num_tx_pol):
                    e_vec = c_t_pols[tp]
                    for b_idx in range(num_bounces):
                        mat = mat_by_obj[b_objs[b_idx]]
                        k_i = seg_dirs[b_idx]
                        k_s = seg_dirs[b_idx + 1]
                        n_hat = b_normals[b_idx]
                        ity = b_types[b_idx]
                        if ity == int(InteractionType.SPECULAR):
                            j_mat = mat.eval_reflection(k_i, n_hat, frequency=frequency)
                        elif ity == int(InteractionType.REFRACTION):
                            j_mat = mat.eval_refraction(k_i, n_hat, frequency=frequency)
                        elif ity == int(InteractionType.DIFFUSE):
                            j_mat = mat.eval_diffuse(
                                k_i, k_s, n_hat, e_vec, solid_angle, frequency=frequency
                            )
                        else:
                            j_mat = torch.eye(4, dtype=dtype, device=device)
                        e_vec = torch.matmul(j_mat.to(dtype=dtype, device=device), e_vec)
                    e_rx_pols.append(e_vec)

                # Spreading factor and propagation phase
                if is_diffuse and num_bounces >= 1:
                    # For diffuse scattering: 1 / (4*pi * d_1 * d_2) * lambda
                    spread = wavelength / (4.0 * PI * seg_lens[0] * seg_lens[-1])
                else:
                    spread = wavelength / (4.0 * PI * total_dist)

                prop_phase = -k0 * total_dist

                # Synthetic array phase offsets: [num_rx_ant, num_tx_ant]
                if synthetic_array:
                    tx_phase = k0 * torch.matmul(tx_ant_offsets[t], k_t)  # [Ta]
                    rx_phase = k0 * torch.matmul(rx_ant_offsets[r], k_r)  # [Ra]
                    total_phase = prop_phase + rx_phase.unsqueeze(1) + tx_phase.unsqueeze(0)
                else:
                    total_phase = prop_phase.expand(num_rx_ant, num_tx_ant)

                cos_p = torch.cos(total_phase)
                sin_p = torch.sin(total_phase)

                # Combine polarization dot products for every (rx_ant, tx_ant) pair.
                pol_re = torch.empty((num_rx_pol, num_tx_pol), dtype=dtype, device=device)
                pol_im = torch.empty((num_rx_pol, num_tx_pol), dtype=dtype, device=device)
                for rp in range(num_rx_pol):
                    for tp in range(num_tx_pol):
                        dot_c = jones_vec_dot(c_r_pols[rp], e_rx_pols[tp])
                        pol_re[rp, tp] = dot_c.real
                        pol_im[rp, tp] = dot_c.imag

                rp_t = torch.tensor(rx_pol_idx, dtype=torch.long, device=device)
                tp_t = torch.tensor(tx_pol_idx, dtype=torch.long, device=device)
                dot_re = pol_re[rp_t.unsqueeze(1), tp_t.unsqueeze(0)]
                dot_im = pol_im[rp_t.unsqueeze(1), tp_t.unsqueeze(0)]

                a_real[r, :, t, :, p] = spread * (dot_re * cos_p - dot_im * sin_p)
                a_imag[r, :, t, :, p] = spread * (dot_re * sin_p + dot_im * cos_p)

    return Paths(
        a=(a_real, a_imag),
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
