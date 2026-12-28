#
# SPDX-FileCopyrightText: Copyright (c) 2021-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""RCS solver: compute propagation paths scattered by sensing targets.

Ported from ``sionna/rt/rcs/solver.py`` (Sionna RT 2.2.1).
Backed by the Rust + CUDA SAH BVH and pure-PyTorch differentiable EM
field evaluation — zero Mitsuba or Dr.Jit dependencies.
"""

from __future__ import annotations

import math
from numbers import Integral
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch import Tensor

from sionna_rs._ops.rt import bvh as _bvh_ops
from sionna_rs._ops.rt.path_solvers import trace_paths
from sionna_rs.rt.antenna_pattern import antenna_pattern_to_world_implicit
from sionna_rs.rt.constants import (
    INVALID_SHAPE,
    PI,
    SPEED_OF_LIGHT,
    InteractionType,
)
from sionna_rs.rt.path_solvers.paths import Paths
from sionna_rs.rt.scene import Scene
from sionna_rs.rt.utils.geometry import rotation_matrix, theta_phi_from_unit_vec
from sionna_rs.rt.utils.jones import jones_matrix_from_real_imag, jones_vec_dot

from .scattering_points import ScatteringPoints

_INV_SQRT_4PI = 1.0 / math.sqrt(4.0 * PI)


class RCSSolver:
    r"""Radar cross-section (RCS) propagation path solver.

    Computes all propagation paths of the form

    .. math::
        \text{TX} \rightarrow \dots \rightarrow \text{SP} \rightarrow \dots \rightarrow \text{RX}

    connecting every transmitter to every receiver via the scattering points
    (``SP``) of all :class:`~sionna_rs.rt.rcs.SensingTarget` objects in the scene.
    """

    def __init__(self, deterministic: bool = False) -> None:
        self._deterministic = bool(deterministic)
        self._loop_mode = "symbolic"

    @property
    def loop_mode(self) -> str:
        """Compatibility property (``'symbolic'`` or ``'evaluated'``)."""
        return self._loop_mode

    @loop_mode.setter
    def loop_mode(self, mode: str) -> None:
        if mode not in ("evaluated", "symbolic"):
            raise ValueError("Invalid loop mode. Must be either 'evaluated' or 'symbolic'")
        self._loop_mode = mode

    def __call__(
        self,
        scene: Scene,
        max_depth: int = 3,
        buffer_size_per_sp: int = 100_000,
        samples_per_sp: int = 100_000,
        synthetic_array: bool = True,
        los: bool = True,
        specular_reflection: bool = True,
        refraction: bool = True,
        seed: int | None = None,
    ) -> Paths:
        if not isinstance(scene, Scene):
            raise TypeError("`scene` must be an instance of Scene")
        if isinstance(max_depth, bool) or not isinstance(max_depth, Integral):
            raise TypeError("`max_depth` must be an integer")
        if max_depth < 1:
            raise ValueError("`max_depth` must be greater than or equal to one")
        if isinstance(buffer_size_per_sp, bool) or not isinstance(buffer_size_per_sp, Integral):
            raise TypeError("`buffer_size_per_sp` must be an integer")
        if buffer_size_per_sp < 1:
            raise ValueError("`buffer_size_per_sp` must be greater than or equal to one")
        if isinstance(samples_per_sp, bool) or not isinstance(samples_per_sp, Integral):
            raise TypeError("`samples_per_sp` must be an integer")
        if samples_per_sp < 1:
            raise ValueError("`samples_per_sp` must be greater than or equal to one")
        if not isinstance(synthetic_array, bool):
            raise TypeError("`synthetic_array` must be a bool")
        if not synthetic_array:
            raise NotImplementedError("synthetic_array=False requires per-element ray tracing")
        if not isinstance(los, bool):
            raise TypeError("`los` must be a bool")
        if not isinstance(specular_reflection, bool):
            raise TypeError("`specular_reflection` must be a bool")
        if not isinstance(refraction, bool):
            raise TypeError("`refraction` must be a bool")
        if seed is None:
            seed = int(np.random.randint(1 << 31))
        elif isinstance(seed, bool) or not isinstance(seed, Integral):
            raise TypeError("`seed` must be an integer")
        elif seed < 0:
            raise ValueError("`seed` must be greater than or equal to zero")

        if len(scene.transmitters) == 0:
            raise ValueError("Scene has no transmitters")
        if len(scene.receivers) == 0:
            raise ValueError("Scene has no receivers")
        if any(tx.array is not None and tx.array is not scene.tx_array
               for tx in scene.transmitters.values()):
            raise NotImplementedError("Per-site arrays are currently supported only by RadioMapSolver")
        if scene.tx_array is None or scene.rx_array is None:
            raise ValueError("`scene.tx_array` and `scene.rx_array` must be configured")

        sensing_targets = list(scene.sensing_targets.values())
        if len(sensing_targets) == 0:
            raise ValueError("Scene has no sensing targets")

        dtype = scene.dtype
        out_device = scene.device
        # Small-N sensing setups (typically 1..64 scattering points) run ~8x faster
        # when small-tensor EM math executes on CPU and transfers outputs once to CUDA.
        use_cpu_fast = out_device.type == "cuda"
        device = torch.device("cpu") if use_cpu_fast else out_device
        wavelength = scene.wavelength
        frequency = scene.frequency
        k0 = 2.0 * PI / wavelength

        # Ensure BVH is built so object_id -> material mapping is up to date.
        _ = scene.bvh
        mat_by_obj = scene._material_per_object

        tx_list = list(scene.transmitters.values())
        rx_list = list(scene.receivers.values())
        num_tx = len(tx_list)
        num_rx = len(rx_list)

        tx_pos = torch.stack([tx.position.to(dtype=dtype, device=device) for tx in tx_list], dim=0)
        rx_pos = torch.stack([rx.position.to(dtype=dtype, device=device) for rx in rx_list], dim=0)
        tx_vel = torch.stack([tx.velocity.to(dtype=dtype, device=device) for tx in tx_list], dim=0)
        rx_vel = torch.stack([rx.velocity.to(dtype=dtype, device=device) for rx in rx_list], dim=0)
        tx_rot = torch.stack(
            [rotation_matrix(tx.orientation.to(dtype=dtype, device=device)) for tx in tx_list],
            dim=0,
        )
        rx_rot = torch.stack(
            [rotation_matrix(rx.orientation.to(dtype=dtype, device=device)) for rx in rx_list],
            dim=0,
        )

        # Gather all sensing target geometry & scattering points.
        st_positions = torch.stack(
            [st.position.to(dtype=dtype, device=device) for st in sensing_targets], dim=0
        )
        st_orientations = torch.stack(
            [st.orientation.to(dtype=dtype, device=device) for st in sensing_targets], dim=0
        )
        st_velocities = torch.stack(
            [st.velocity.to(dtype=dtype, device=device) for st in sensing_targets], dim=0
        )
        st_scalings = torch.stack(
            [st.scaling.to(dtype=dtype, device=device) for st in sensing_targets], dim=0
        )
        st_half_extents = torch.stack(
            [st.lcs_half_extents.to(dtype=dtype, device=device) for st in sensing_targets], dim=0
        )
        st_obj_ids = [int(st.object_id) for st in sensing_targets]

        spst = ScatteringPoints().concat([st.scattering_model.spst for st in sensing_targets])
        num_sp = len(spst)
        if num_sp == 0:
            raise ValueError("The sensing targets of the scene have no scattering points")

        num_sp_per_st = [len(st.scattering_model.spst) for st in sensing_targets]
        spst_st_indices = torch.tensor(
            np.repeat(np.arange(len(sensing_targets)), num_sp_per_st),
            dtype=torch.long,
            device=device,
        )
        spst_lcs_positions = spst.scaled_lcs_positions(st_scalings, spst_st_indices)
        spst_positions = spst.gcs_positions(
            st_positions, st_orientations, spst_st_indices, st_scalings=st_scalings
        )
        spst_half_extents = st_half_extents[spst_st_indices]
        spst_inside_own_box = (
            torch.abs(spst_lcs_positions) <= (spst_half_extents + 1e-5)
        ).all(dim=-1)

        # Collect legs:
        # tx_legs[t][sp] = list of (vertices [B, 3], normals [B, 3], objs [B], types [B])
        # rx_legs[r][sp] = list of (vertices [B, 3], normals [B, 3], objs [B], types [B])
        tx_legs: Dict[Tuple[int, int], List[Tuple[List[Tensor], List[Tensor], List[int], List[int]]]] = {}
        rx_legs: Dict[Tuple[int, int], List[Tuple[List[Tensor], List[Tensor], List[int], List[int]]]] = {}

        if los:
            self._collect_los_legs(
                scene,
                tx_pos,
                rx_pos,
                spst_positions,
                spst_st_indices,
                spst_inside_own_box,
                st_obj_ids,
                tx_legs,
                rx_legs,
            )

        if max_depth > 1 and (specular_reflection or refraction):
            self._collect_multibounce_legs(
                scene,
                sensing_targets,
                tx_pos,
                rx_pos,
                spst_positions,
                spst_st_indices,
                spst_inside_own_box,
                max_leg_depth=max_depth - 1,
                samples_per_sp=samples_per_sp,
                buffer_size_per_sp=buffer_size_per_sp,
                specular_reflection=specular_reflection,
                refraction=refraction,
                seed=int(seed),
                tx_legs=tx_legs,
                rx_legs=rx_legs,
            )

        # Pair legs per (r, t) sharing a scattering point `sp` with total depth <= max_depth.
        paired_per_rt: List[List[List[dict]]] = [
            [[] for _ in range(num_tx)] for _ in range(num_rx)
        ]
        max_paths = 0
        for r in range(num_rx):
            for t in range(num_tx):
                for sp in range(num_sp):
                    l1_list = tx_legs.get((t, sp), [])
                    l2_list = rx_legs.get((r, sp), [])
                    if not l1_list or not l2_list:
                        continue
                    for leg1 in l1_list:
                        for leg2 in l2_list:
                            total_d = len(leg1[3]) + 1 + len(leg2[3])
                            if total_d <= max_depth:
                                paired_per_rt[r][t].append(
                                    {"sp": sp, "leg1": leg1, "leg2": leg2}
                                )
                if len(paired_per_rt[r][t]) > max_paths:
                    max_paths = len(paired_per_rt[r][t])

        tx_array = scene.tx_array
        rx_array = scene.rx_array
        num_tx_ant = tx_array.num_ant
        num_rx_ant = rx_array.num_ant
        num_tx_pol = len(tx_array.antenna_pattern.patterns)
        num_rx_pol = len(rx_array.antenna_pattern.patterns)

        if max_paths == 0:
            z_a = torch.zeros((num_rx, num_rx_ant, num_tx, num_tx_ant, 0), dtype=dtype, device=out_device)
            z_p = torch.zeros((num_rx, num_tx, 0), dtype=dtype, device=out_device)
            return Paths(
                a=(z_a, z_a.clone()),
                tau=z_p,
                theta_t=z_p.clone(),
                phi_t=z_p.clone(),
                theta_r=z_p.clone(),
                phi_r=z_p.clone(),
                interactions=torch.zeros((num_rx, num_tx, max_depth, 0), dtype=torch.uint8, device=out_device),
                vertices=torch.zeros((num_rx, num_tx, max_depth, 0, 3), dtype=dtype, device=out_device),
                objects=torch.full((num_rx, num_tx, max_depth, 0), -1, dtype=torch.int32, device=out_device),
                valid=torch.zeros((num_rx, num_tx, 0), dtype=torch.bool, device=out_device),
                doppler=z_p.clone(),
                synthetic_array=synthetic_array,
            )

        a_real = torch.zeros((num_rx, num_rx_ant, num_tx, num_tx_ant, max_paths), dtype=dtype, device=device)
        a_imag = torch.zeros_like(a_real)
        tau = torch.zeros((num_rx, num_tx, max_paths), dtype=dtype, device=device)
        theta_t = torch.zeros((num_rx, num_tx, max_paths), dtype=dtype, device=device)
        phi_t = torch.zeros((num_rx, num_tx, max_paths), dtype=dtype, device=device)
        theta_r = torch.zeros((num_rx, num_tx, max_paths), dtype=dtype, device=device)
        phi_r = torch.zeros((num_rx, num_tx, max_paths), dtype=dtype, device=device)
        doppler = torch.zeros((num_rx, num_tx, max_paths), dtype=dtype, device=device)
        interactions = torch.zeros((num_rx, num_tx, max_depth, max_paths), dtype=torch.uint8, device=device)
        vertices = torch.zeros((num_rx, num_tx, max_depth, max_paths, 3), dtype=dtype, device=device)
        objects = torch.full((num_rx, num_tx, max_depth, max_paths), -1, dtype=torch.int32, device=device)
        valid = torch.zeros((num_rx, num_tx, max_paths), dtype=torch.bool, device=device)

        tx_ant_offsets = [
            tx_array.rotated_positions(
                wavelength, tx.orientation.to(dtype=dtype, device=device), expand_patterns=True
            ).to(dtype=dtype, device=device)
            for tx in tx_list
        ]
        rx_ant_offsets = [
            rx_array.rotated_positions(
                wavelength, rx.orientation.to(dtype=dtype, device=device), expand_patterns=True
            ).to(dtype=dtype, device=device)
            for rx in rx_list
        ]
        # Match the [polarization, physical element] order of expand_patterns.
        rp_t = torch.arange(num_rx_ant, device=device) // rx_array.array_size
        tp_t = torch.arange(num_tx_ant, device=device) // tx_array.array_size

        rx_aperture = wavelength * _INV_SQRT_4PI

        # Flatten all paired paths into N-length batched tensors for vectorized EM evaluation.
        flat_r: List[int] = []
        flat_t: List[int] = []
        flat_p: List[int] = []
        flat_sp: List[int] = []
        flat_items: List[dict] = []
        for r in range(num_rx):
            for t in range(num_tx):
                for p, item in enumerate(paired_per_rt[r][t]):
                    flat_r.append(r)
                    flat_t.append(t)
                    flat_p.append(p)
                    flat_sp.append(item["sp"])
                    flat_items.append(item)

        n_valid = len(flat_items)
        r_idx = torch.tensor(flat_r, dtype=torch.long, device=device)
        t_idx = torch.tensor(flat_t, dtype=torch.long, device=device)
        p_idx = torch.tensor(flat_p, dtype=torch.long, device=device)
        sp_idx = torch.tensor(flat_sp, dtype=torch.long, device=device)
        st_idx = spst_st_indices[sp_idx]  # [N]

        # Fast-path when all legs are LoS (the dominant case for max_depth == 1)
        all_los = all(
            len(it["leg1"][3]) == 0 and len(it["leg2"][3]) == 0 for it in flat_items
        )

        if all_los:
            p_tx = tx_pos[t_idx]              # [N, 3]
            p_sp = spst_positions[sp_idx]     # [N, 3]
            p_rx = rx_pos[r_idx]              # [N, 3]
            v1 = p_sp - p_tx
            v2 = p_rx - p_sp
            d1 = torch.linalg.norm(v1, dim=-1).clamp_min(1e-9)
            d2 = torch.linalg.norm(v2, dim=-1).clamp_min(1e-9)
            k_t = v1 / d1.unsqueeze(-1)
            k_i_sp = k_t
            k_s_sp = v2 / d2.unsqueeze(-1)
            k_r = -k_s_sp

            vertices[r_idx, t_idx, 0, p_idx] = p_sp
            st_obj_t = torch.tensor(st_obj_ids, dtype=torch.int32, device=device)
            objects[r_idx, t_idx, 0, p_idx] = st_obj_t[st_idx]
            interactions[r_idx, t_idx, 0, p_idx] = int(InteractionType.SENSING)
        else:
            # General multi-bounce legs: collect per-path leg directions & distances
            d1_l: List[Tensor] = []
            d2_l: List[Tensor] = []
            k_t_l: List[Tensor] = []
            k_i_sp_l: List[Tensor] = []
            k_s_sp_l: List[Tensor] = []
            k_r_l: List[Tensor] = []
            dirs1_all: List[List[Tensor]] = []
            dirs2_all: List[List[Tensor]] = []
            for idx_n, item in enumerate(flat_items):
                r, t, p = flat_r[idx_n], flat_t[idx_n], flat_p[idx_n]
                sp = flat_sp[idx_n]
                sti = int(st_idx[idx_n].item())
                sp_pos = spst_positions[sp]
                l1_verts, l1_norms, l1_objs, l1_types = item["leg1"]
                l2_verts, l2_norms, l2_objs, l2_types = item["leg2"]

                pts1 = [tx_pos[t]] + l1_verts + [sp_pos]
                vecs1 = [pts1[i + 1] - pts1[i] for i in range(len(pts1) - 1)]
                lens1 = [torch.linalg.norm(v).clamp_min(1e-9) for v in vecs1]
                dirs1 = [v / l for v, l in zip(vecs1, lens1)]
                d1_l.append(sum(lens1))

                pts2 = [sp_pos] + l2_verts + [rx_pos[r]]
                vecs2 = [pts2[i + 1] - pts2[i] for i in range(len(pts2) - 1)]
                lens2 = [torch.linalg.norm(v).clamp_min(1e-9) for v in vecs2]
                dirs2 = [v / l for v, l in zip(vecs2, lens2)]
                d2_l.append(sum(lens2))

                k_t_l.append(dirs1[0])
                k_i_sp_l.append(dirs1[-1])
                k_s_sp_l.append(dirs2[0])
                k_r_l.append(-dirs2[-1])
                dirs1_all.append(dirs1)
                dirs2_all.append(dirs2)

                d_cursor = 0
                for v_pt, o_id, ity in zip(l1_verts, l1_objs, l1_types):
                    vertices[r, t, d_cursor, p] = v_pt
                    objects[r, t, d_cursor, p] = o_id
                    interactions[r, t, d_cursor, p] = ity
                    d_cursor += 1
                vertices[r, t, d_cursor, p] = sp_pos
                objects[r, t, d_cursor, p] = st_obj_ids[sti]
                interactions[r, t, d_cursor, p] = int(InteractionType.SENSING)
                d_cursor += 1
                for v_pt, o_id, ity in zip(l2_verts, l2_objs, l2_types):
                    vertices[r, t, d_cursor, p] = v_pt
                    objects[r, t, d_cursor, p] = o_id
                    interactions[r, t, d_cursor, p] = ity
                    d_cursor += 1

            d1 = torch.stack(d1_l, dim=0)
            d2 = torch.stack(d2_l, dim=0)
            k_t = torch.stack(k_t_l, dim=0)
            k_i_sp = torch.stack(k_i_sp_l, dim=0)
            k_s_sp = torch.stack(k_s_sp_l, dim=0)
            k_r = torch.stack(k_r_l, dim=0)

        th_t, ph_t = theta_phi_from_unit_vec(k_t)
        th_r, ph_r = theta_phi_from_unit_vec(k_r)
        total_dist = d1 + d2
        dop_act = (
            (tx_vel[t_idx] * k_t).sum(dim=-1)
            + (st_velocities[st_idx] * (k_s_sp - k_i_sp)).sum(dim=-1)
            + (rx_vel[r_idx] * k_r).sum(dim=-1)
        ) / wavelength

        theta_t[r_idx, t_idx, p_idx] = th_t
        phi_t[r_idx, t_idx, p_idx] = ph_t
        theta_r[r_idx, t_idx, p_idx] = th_r
        phi_r[r_idx, t_idx, p_idx] = ph_r
        tau[r_idx, t_idx, p_idx] = total_dist / SPEED_OF_LIGHT
        doppler[r_idx, t_idx, p_idx] = dop_act

        # Batched TX & RX antenna patterns: each [N, 4]
        c_t_pols = [
            antenna_pattern_to_world_implicit(
                tx_array.antenna_pattern[pol], tx_rot[t_idx], k_t, direction="out"
            )
            for pol in range(num_tx_pol)
        ]
        c_r_pols = [
            antenna_pattern_to_world_implicit(
                rx_array.antenna_pattern[pol], rx_rot[r_idx], k_r, direction="in"
            )
            for pol in range(num_rx_pol)
        ]

        # Batched scattering point Jones matrices: [N, 2, 2] -> [N, 4, 4]
        j_re, j_im = spst.eval_jones_matrix(
            k_i_sp, k_s_sp, st_orientations, st_idx, sp_idx, int(seed)
        )
        j_sp = jones_matrix_from_real_imag(j_re, j_im)  # [N, 4, 4]

        spread_1 = (_INV_SQRT_4PI / d1).unsqueeze(-1)  # [N, 1]
        spread_2 = (_INV_SQRT_4PI / d2).unsqueeze(-1)  # [N, 1]

        if all_los:
            e_rx_pols = [
                torch.matmul(j_sp, (c_t_pols[tp] * spread_1).unsqueeze(-1)).squeeze(-1) * spread_2
                for tp in range(num_tx_pol)
            ]
        else:
            e_rx_pols = []
            for tp in range(num_tx_pol):
                e_list = []
                for idx_n, item in enumerate(flat_items):
                    _, l1_norms, l1_objs, l1_types = item["leg1"]
                    _, l2_norms, l2_objs, l2_types = item["leg2"]
                    e_vec = c_t_pols[tp][idx_n]
                    for b_idx in range(len(l1_types)):
                        mat = mat_by_obj[l1_objs[b_idx]]
                        ity = l1_types[b_idx]
                        if ity == int(InteractionType.SPECULAR):
                            jm = mat.eval_reflection(dirs1_all[idx_n][b_idx], l1_norms[b_idx], frequency=frequency)
                        elif ity == int(InteractionType.REFRACTION):
                            jm = mat.eval_refraction(dirs1_all[idx_n][b_idx], l1_norms[b_idx], frequency=frequency)
                        else:
                            jm = torch.eye(4, dtype=dtype, device=device)
                        e_vec = torch.matmul(jm.to(dtype=dtype, device=device), e_vec)
                    e_vec = e_vec * spread_1[idx_n]
                    e_vec = torch.matmul(j_sp[idx_n], e_vec)
                    for b_idx in range(len(l2_types)):
                        mat = mat_by_obj[l2_objs[b_idx]]
                        ity = l2_types[b_idx]
                        if ity == int(InteractionType.SPECULAR):
                            jm = mat.eval_reflection(dirs2_all[idx_n][b_idx], l2_norms[b_idx], frequency=frequency)
                        elif ity == int(InteractionType.REFRACTION):
                            jm = mat.eval_refraction(dirs2_all[idx_n][b_idx], l2_norms[b_idx], frequency=frequency)
                        else:
                            jm = torch.eye(4, dtype=dtype, device=device)
                        e_vec = torch.matmul(jm.to(dtype=dtype, device=device), e_vec)
                    e_list.append(e_vec * spread_2[idx_n])
                e_rx_pols.append(torch.stack(e_list, dim=0))

        prop_phase = -k0 * total_dist  # [N]
        tx_off_t = torch.stack(tx_ant_offsets, dim=0)  # [T, Ta, 3]
        rx_off_t = torch.stack(rx_ant_offsets, dim=0)  # [R, Ra, 3]
        tx_phase = k0 * torch.matmul(tx_off_t[t_idx], k_t.unsqueeze(-1)).squeeze(-1)  # [N, Ta]
        rx_phase = k0 * torch.matmul(rx_off_t[r_idx], k_r.unsqueeze(-1)).squeeze(-1)  # [N, Ra]
        total_phase = prop_phase.unsqueeze(1).unsqueeze(2) + rx_phase.unsqueeze(2) + tx_phase.unsqueeze(1)

        cos_p = torch.cos(total_phase)
        sin_p = torch.sin(total_phase)

        pol_re = torch.empty((n_valid, num_rx_pol, num_tx_pol), dtype=dtype, device=device)
        pol_im = torch.empty((n_valid, num_rx_pol, num_tx_pol), dtype=dtype, device=device)
        for rp in range(num_rx_pol):
            for tp in range(num_tx_pol):
                dot_c = jones_vec_dot(c_r_pols[rp], e_rx_pols[tp])
                pol_re[:, rp, tp] = dot_c.real
                pol_im[:, rp, tp] = dot_c.imag

        dot_re = pol_re[:, rp_t.unsqueeze(1), tp_t.unsqueeze(0)]  # [N, Ra, Ta]
        dot_im = pol_im[:, rp_t.unsqueeze(1), tp_t.unsqueeze(0)]  # [N, Ra, Ta]

        a_real[r_idx, :, t_idx, :, p_idx] = rx_aperture * (dot_re * cos_p - dot_im * sin_p)
        a_imag[r_idx, :, t_idx, :, p_idx] = rx_aperture * (dot_re * sin_p + dot_im * cos_p)
        valid[r_idx, t_idx, p_idx] = True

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

    @staticmethod
    def _collect_los_legs(
        scene: Scene,
        tx_pos: Tensor,
        rx_pos: Tensor,
        spst_positions: Tensor,
        spst_st_indices: Tensor,
        spst_inside_own_box: Tensor,
        st_obj_ids: List[int],
        tx_legs: Dict,
        rx_legs: Dict,
    ) -> None:
        """Vectorized LoS occlusion test for all (TX, SP) and (RX, SP) pairs."""
        num_tx = tx_pos.shape[0]
        num_rx = rx_pos.shape[0]
        num_sp = spst_positions.shape[0]
        device = tx_pos.device

        # Test TX -> SP
        o_tx = tx_pos.unsqueeze(1).expand(num_tx, num_sp, 3).reshape(-1, 3)
        p_sp_tx = spst_positions.unsqueeze(0).expand(num_tx, num_sp, 3).reshape(-1, 3)
        diff_tx = p_sp_tx - o_tx
        dist_tx = torch.linalg.norm(diff_tx, dim=-1).clamp_min(1e-6)
        dir_tx = diff_tx / dist_tx.unsqueeze(-1)
        t_tx, _, ids_tx, _ = scene.trace_closest(o_tx, dir_tx, t_min=1e-4, t_max=1e9)
        hit_mask_tx = (t_tx.to(device=dist_tx.device) < (dist_tx - 1e-4)).reshape(num_tx, num_sp)
        hit_obj_tx = ids_tx[:, 0].to(device=dist_tx.device).reshape(num_tx, num_sp)

        for t in range(num_tx):
            for sp in range(num_sp):
                is_hit = bool(hit_mask_tx[t, sp].item())
                own_id = st_obj_ids[int(spst_st_indices[sp].item())]
                inside = bool(spst_inside_own_box[sp].item())
                if (not is_hit) or (inside and int(hit_obj_tx[t, sp].item()) == own_id):
                    tx_legs.setdefault((t, sp), []).append(([], [], [], []))

        # Test RX -> SP (same geometry as SP -> RX)
        o_rx = rx_pos.unsqueeze(1).expand(num_rx, num_sp, 3).reshape(-1, 3)
        p_sp_rx = spst_positions.unsqueeze(0).expand(num_rx, num_sp, 3).reshape(-1, 3)
        diff_rx = p_sp_rx - o_rx
        dist_rx = torch.linalg.norm(diff_rx, dim=-1).clamp_min(1e-6)
        dir_rx = diff_rx / dist_rx.unsqueeze(-1)
        t_rx, _, ids_rx, _ = scene.trace_closest(o_rx, dir_rx, t_min=1e-4, t_max=1e9)
        hit_mask_rx = (t_rx.to(device=dist_rx.device) < (dist_rx - 1e-4)).reshape(num_rx, num_sp)
        hit_obj_rx = ids_rx[:, 0].to(device=dist_rx.device).reshape(num_rx, num_sp)

        for r in range(num_rx):
            for sp in range(num_sp):
                is_hit = bool(hit_mask_rx[r, sp].item())
                own_id = st_obj_ids[int(spst_st_indices[sp].item())]
                inside = bool(spst_inside_own_box[sp].item())
                if (not is_hit) or (inside and int(hit_obj_rx[r, sp].item()) == own_id):
                    rx_legs.setdefault((r, sp), []).append(([], [], [], []))

        del device

    @staticmethod
    def _collect_multibounce_legs(
        scene: Scene,
        sensing_targets: list,
        tx_pos: Tensor,
        rx_pos: Tensor,
        spst_positions: Tensor,
        spst_st_indices: Tensor,
        spst_inside_own_box: Tensor,
        *,
        max_leg_depth: int,
        samples_per_sp: int,
        buffer_size_per_sp: int,
        specular_reflection: bool,
        refraction: bool,
        seed: int,
        tx_legs: Dict,
        rx_legs: Dict,
    ) -> None:
        """Trace multi-bounce (specular/refraction) legs from SPs to TXs and RXs."""
        num_tx = tx_pos.shape[0]
        num_rx = rx_pos.shape[0]
        dtype = tx_pos.dtype
        device = tx_pos.device

        # Trace per target so that if a scattering point lies inside its own
        # target's box, that target's own mesh is excluded from the BVH.
        dev_pos = torch.cat([tx_pos, rx_pos], dim=0)  # [num_tx + num_rx, 3]
        for st_idx, st in enumerate(sensing_targets):
            sp_ids = [
                sp
                for sp in range(spst_positions.shape[0])
                if int(spst_st_indices[sp].item()) == st_idx
            ]
            if not sp_ids:
                continue

            sp_pos_sub = spst_positions[sp_ids]
            any_inside = any(bool(spst_inside_own_box[sp].item()) for sp in sp_ids)

            if any_inside:
                # Build BVH excluding this target's own triangles.
                verts_l: List[Tensor] = []
                faces_l: List[Tensor] = []
                obj_ids_l: List[Tensor] = []
                v_offset = 0
                for obj in scene.objects.values():
                    if obj is st or obj.num_faces == 0:
                        continue
                    v_w = obj.world_vertices().to(dtype=torch.float32, device="cpu")
                    f_i = obj.faces.to(dtype=torch.int32, device="cpu") + v_offset
                    o_i = torch.full((obj.num_faces,), int(obj.object_id), dtype=torch.int32)
                    verts_l.append(v_w)
                    faces_l.append(f_i)
                    obj_ids_l.append(o_i)
                    v_offset += int(v_w.shape[0])
                if not faces_l:
                    continue
                bvh_sub = _bvh_ops.build_bvh(
                    torch.cat(verts_l, dim=0),
                    torch.cat(faces_l, dim=0),
                    torch.cat(obj_ids_l, dim=0),
                )
            else:
                bvh_sub = scene.bvh

            traced = trace_paths(
                bvh_sub,
                tx_positions=sp_pos_sub,
                rx_positions=dev_pos,
                max_depth=max_leg_depth,
                num_samples=samples_per_sp,
                max_paths_per_pair=min(buffer_size_per_sp, 1024),
                los=False,
                specular_reflection=specular_reflection,
                diffuse_reflection=False,
                refraction=refraction,
            )

            v_t = traced["vertices"].to(dtype=dtype, device=device)      # [R+T, S, D, P, 3]
            n_t = traced["normals"].to(dtype=dtype, device=device)       # [R+T, S, D, P, 3]
            o_t = traced["objects"].to(device=device)                    # [R+T, S, D, P]
            i_t = traced["interactions"].to(device=device)               # [R+T, S, D, P]
            val_t = traced["valid"].to(device=device)                    # [R+T, S, P]

            num_p = val_t.shape[2]
            for local_s, sp in enumerate(sp_ids):
                for dev_i in range(num_tx + num_rx):
                    for p in range(num_p):
                        if not bool(val_t[dev_i, local_s, p].item()):
                            continue
                        verts_b: List[Tensor] = []
                        norms_b: List[Tensor] = []
                        objs_b: List[int] = []
                        types_b: List[int] = []
                        for d in range(max_leg_depth):
                            ity = int(i_t[dev_i, local_s, d, p].item())
                            if ity == int(InteractionType.NONE):
                                break
                            verts_b.append(v_t[dev_i, local_s, d, p])
                            norms_b.append(n_t[dev_i, local_s, d, p])
                            objs_b.append(int(o_t[dev_i, local_s, d, p].item()))
                            types_b.append(ity)
                        if not types_b:
                            continue
                        if dev_i < num_tx:
                            # Leg was traced SP -> TX; reverse to TX -> SP.
                            tx_legs.setdefault((dev_i, sp), []).append(
                                (
                                    list(reversed(verts_b)),
                                    list(reversed(norms_b)),
                                    list(reversed(objs_b)),
                                    list(reversed(types_b)),
                                )
                            )
                        else:
                            r_idx = dev_i - num_tx
                            rx_legs.setdefault((r_idx, sp), []).append(
                                (verts_b, norms_b, objs_b, types_b)
                            )
