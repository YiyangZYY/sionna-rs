"""Planar reflections following Sionna RT 2.2.1's
`sionna/rt/radio_map_solvers/radio_map_solver.py`.
"""

import warnings

import torch
from torch import Tensor

from sionna_rs._ops.rt import radio_map_solvers as _radio_map_ops
from sionna_rs.rt.antenna_pattern import IsoPattern
from sionna_rs.rt.constants import PI
from sionna_rs.rt.radio_map_solvers.planar_radio_map import PlanarRadioMap
from sionna_rs.rt.radio_map_solvers.precoding import element_gain, precoded_gain
from sionna_rs.rt.radio_materials.radio_material import (
    RadioMaterial,
    complex_relative_permittivity,
    itu_coefficients_single_layer_slab,
)
from sionna_rs.rt.utils.fibonacci import fibonacci_lattice
from sionna_rs.rt.utils.geometry import rotation_matrix


def shoot_and_accumulate_planar(
    scene,
    rmap: PlanarRadioMap,
    pg_flat: Tensor,
    tx_list,
    *,
    tx_array,
    weights: Tensor | None,
    samples_per_tx: int,
    max_depth: int,
    specular_reflection: bool,
    refraction: bool,
) -> None:
    dtype = scene.dtype
    device = scene.device
    wavelength = scene.wavelength
    frequency = scene.frequency

    plane_c = rmap.center
    plane_rot = rmap.to_world
    plane_n = plane_rot[:, 2]
    ny, nx = rmap.cells_per_dim
    cs_x = float(rmap.cell_size[0].item())
    cs_y = float(rmap.cell_size[1].item())
    cell_area = cs_x * cs_y
    sx = nx * cs_x
    sy = ny * cs_y

    solid_angle = 4.0 * PI / float(samples_per_tx)
    mat_by_obj = scene._material_per_object

    if specular_reflection and not refraction:
        # The native kernel traces unit-power rays for explicit beams.
        # Beam gains can then be differentiated outside the traversal.
        if weights is not None and torch.is_grad_enabled():
            warnings.warn(
                "Specular beam maps use scalar reflectivity at 45 degrees. "
                "Beam weights and orientation support gradients. Reflected power "
                "has no gradients for materials, placement or map geometry.",
                UserWarning, stacklevel=3,
            )
        max_oid = max(mat_by_obj.keys(), default=0)
        obj_refl = torch.zeros(max_oid + 1, dtype=torch.float32, device=device)
        uniq_std: list[RadioMaterial] = []
        std_mat_to_u: dict[int, int] = {}
        std_oids: list[int] = []
        std_uidx: list[int] = []
        other_mats: list[tuple[int, object]] = []
        for oid, mat in mat_by_obj.items():
            if mat is None:
                continue
            if isinstance(mat, RadioMaterial):
                mid = id(mat)
                u = std_mat_to_u.get(mid)
                if u is None:
                    u = len(uniq_std)
                    std_mat_to_u[mid] = u
                    uniq_std.append(mat)
                std_oids.append(int(oid))
                std_uidx.append(u)
            else:
                other_mats.append((int(oid), mat))

        if uniq_std:
            # Evaluate the handful of scalar material reflectivities on CPU (~0.08 ms)
            # and upload the tiny [max_oid + 1] table to `device` in one shot.
            omega = 2.0 * PI * float(frequency)
            eta_list = []
            for m in uniq_std:
                if m._frequency_update_callback is not None:
                    m.frequency_update(frequency)
                eta_list.append(
                    complex_relative_permittivity(
                        m._eta_r.detach().to(dtype=dtype, device="cpu"),
                        m._sigma.detach().to(dtype=dtype, device="cpu"),
                        omega,
                    )
                )
            eta_u = torch.stack(eta_list, dim=0)
            d_u = torch.stack(
                [m._d.detach().to(dtype=dtype, device="cpu") for m in uniq_std], dim=0
            )
            s_u = torch.stack(
                [m._s.detach().to(dtype=dtype, device="cpu") for m in uniq_std], dim=0
            )
            cos45 = torch.full((len(uniq_std),), 0.70710678, dtype=dtype, device="cpu")
            r_te, r_tm, _, _ = itu_coefficients_single_layer_slab(
                cos45, eta_u, d_u, wavelength
            )
            # Basis-invariant Frobenius power reflectivity: 0.5*(|r_te|^2 + |r_tm|^2)*(1 - s^2)
            refl_u = (
                0.5
                * (r_te.real ** 2 + r_te.imag ** 2 + r_tm.real ** 2 + r_tm.imag ** 2)
                * torch.clamp(1.0 - s_u * s_u, min=0.0)
            ).to(dtype=torch.float32)
            obj_refl_cpu = torch.zeros(max_oid + 1, dtype=torch.float32, device="cpu")
            obj_refl_cpu[torch.tensor(std_oids, dtype=torch.long)] = refl_u[
                torch.tensor(std_uidx, dtype=torch.long)
            ]
            obj_refl = obj_refl_cpu.to(device=device)

        if other_mats:
            k_ref = torch.tensor([[0.70710678, 0.0, -0.70710678]], dtype=dtype, device=device)
            n_ref = torch.tensor([[0.0, 0.0, 1.0]], dtype=dtype, device=device)
            for oid, mat in other_mats:
                jm = mat.eval_reflection(k_ref, n_ref, frequency=frequency)
                obj_refl[oid] = ((jm ** 2).sum() * 0.25).to(dtype=torch.float32, device=device)

        plane_u = plane_rot[:, 0]
        plane_v = plane_rot[:, 1]
        tail_pp = torch.tensor(
            [1.0 / cs_x, 1.0 / cs_y, 0.5 * sx, 0.5 * sy, 1.0 / float(samples_per_tx)],
            dtype=torch.float32,
            device=device,
        )
        plane_params = torch.cat(
            [
                plane_c.to(dtype=torch.float32),
                plane_u.to(dtype=torch.float32),
                plane_v.to(dtype=torch.float32),
                plane_n.to(dtype=torch.float32),
                tail_pp,
            ],
            dim=0,
        )
        coeff = float((wavelength ** 2) * solid_angle / (16.0 * PI * PI * cell_area))
        is_iso = isinstance(tx_array.antenna_pattern, IsoPattern)
        num_tx = len(tx_list)
        tx_pos_all = torch.stack(
            [tx.position.to(dtype=torch.float32, device=device) for tx in tx_list], dim=0
        )
        if is_iso or weights is not None:
            power = None
        else:
            dirs0 = _planar_departures(0, samples_per_tx, samples_per_tx, device).to(dtype)
            tx_rots = torch.stack(
                [rotation_matrix(tx.orientation.to(dtype=dtype, device=device)) for tx in tx_list],
                dim=0,
            )  # [T, 3, 3]
            power = element_gain(
                tx_array.antenna_pattern,
                tx_rots.unsqueeze(1).expand(num_tx, samples_per_tx, 3, 3),
                dirs0.unsqueeze(0).expand(num_tx, samples_per_tx, 3),
            )
        num_cells = nx * ny
        with torch.no_grad():
            cells, contribs = _radio_map_ops.trace_radio_map_planar(
                scene.bvh,
                tx_pos_all,
                power,
                obj_refl,
                plane_params,
                num_rays=samples_per_tx,
                nx=nx,
                ny=ny,
                max_depth=max_depth,
                coeff=coeff,
            )
        pg_pad = torch.zeros((num_tx, num_cells + 4096), dtype=dtype, device=device)
        # Bound the temporary steering tensor to about 2**20 elements.
        step = samples_per_tx
        if weights is not None:
            step = max(1, (1 << 20) // (num_tx * tx_array.array_size))
        for start in range(0, samples_per_tx, step):
            end = min(start + step, samples_per_tx)
            values = contribs[:, start:end].to(dtype=dtype)
            if weights is not None:
                directions = _planar_departures(start, end, samples_per_tx, device).to(dtype)
                gain = precoded_gain(tx_array, tx_list, directions.expand(num_tx, -1, -1), weights)
                # Every bounce of a ray shares its original departure.
                values = values * gain.unsqueeze(-1)
            pg_pad.scatter_add_(1, cells[:, start:end].flatten(1).long(), values.flatten(1))
        pg_flat.add_(pg_pad[:, :num_cells])
        return

    dirs0 = fibonacci_lattice(samples_per_tx, dtype=dtype, device=device)  # [N, 3]
    for t_idx, tx in enumerate(tx_list):
        orig = tx.position.to(dtype=dtype, device=device).unsqueeze(0).expand(samples_per_tx, 3)
        dirs = dirs0.clone()
        tx_rot = rotation_matrix(tx.orientation.to(dtype=dtype, device=device))
        power = element_gain(tx_array.antenna_pattern, tx_rot, dirs)
        # Initial ray trace + reuse next-bounce hit results across depths (halves BVH traversals).
        t_hit, _, ids_hit, n_hit = scene.trace_closest(orig, dirs, t_min=1e-3, t_max=1e9)
        for depth in range(1, max_depth + 1):
            hit_mask = ids_hit[:, 0] >= 0
            if not bool(hit_mask.any().item()):
                break

            # Compact to active hitting rays so subsequent bounces only trace live rays.
            orig = orig[hit_mask]
            dirs = dirs[hit_mask]
            power = power[hit_mask]
            t_hit = t_hit[hit_mask]
            ids_hit = ids_hit[hit_mask]
            n_hit = n_hit[hit_mask]

            # Orient normal toward incoming ray
            dot_dn = (dirs * n_hit).sum(dim=-1, keepdim=True)
            n_oriented = torch.where(dot_dn > 0.0, -n_hit, n_hit)
            hit_pt = orig + dirs * t_hit.unsqueeze(-1)

            # Specular reflection update (with per-object Fresnel reflectance)
            if specular_reflection:
                refl_dirs = dirs - 2.0 * (dirs * n_oriented).sum(dim=-1, keepdim=True) * n_oriented
                n_live = hit_pt.shape[0]
                refl_gain = torch.zeros(n_live, dtype=dtype, device=device)
                hit_objs = ids_hit[:, 0]
                for obj_id in hit_objs.unique().tolist():
                    m_obj = hit_objs == obj_id
                    mat = mat_by_obj[int(obj_id)]
                    j_mat = mat.eval_reflection(dirs[m_obj], n_oriented[m_obj], frequency=frequency)
                    refl_gain[m_obj] = (j_mat ** 2).sum(dim=(-2, -1)) * 0.25

                next_power = power * refl_gain
                # Single BVH trace serves BOTH plane occlusion and the next bounce!
                t_next, _, ids_next, n_next = scene.trace_closest(hit_pt, refl_dirs, t_min=1e-3, t_max=1e9)

                denom = (refl_dirs * plane_n.unsqueeze(0)).sum(dim=-1)
                t_plane = ((plane_c.unsqueeze(0) - hit_pt) * plane_n.unsqueeze(0)).sum(dim=-1) / denom.clamp_min(1e-9).where(denom >= 0, denom.clamp_max(-1e-9))
                plane_ok = (
                    (denom.abs() > 1e-6)
                    & (t_plane > 1e-3)
                    & ((ids_next[:, 0] < 0) | (t_plane < t_next))
                )
                if bool(plane_ok.any().item()):
                    p_int = hit_pt[plane_ok] + refl_dirs[plane_ok] * t_plane[plane_ok].unsqueeze(-1)
                    local = torch.einsum("ji,nj->ni", plane_rot, p_int - plane_c.unsqueeze(0))
                    ix = torch.floor((local[:, 0] + 0.5 * sx) / cs_x).to(torch.long)
                    iy = torch.floor((local[:, 1] + 0.5 * sy) / cs_y).to(torch.long)
                    in_grid = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
                    if bool(in_grid.any().item()):
                        cell_idx = iy[in_grid] * nx + ix[in_grid]
                        cos_inc = denom[plane_ok][in_grid].abs().clamp_min(1e-2)
                        contrib = (
                            (wavelength ** 2)
                            * solid_angle
                            * next_power[plane_ok][in_grid]
                            / (16.0 * PI * PI * cell_area * cos_inc)
                        )
                        pg_flat[t_idx].scatter_add_(0, cell_idx, contrib)

                alive = next_power > 1e-12
                if not bool(alive.any().item()):
                    break
                orig = hit_pt[alive]
                dirs = refl_dirs[alive]
                power = next_power[alive]
                t_hit = t_next[alive]
                ids_hit = ids_next[alive]
                n_hit = n_next[alive]
            elif refraction:
                orig = hit_pt
                t_hit, _, ids_hit, n_hit = scene.trace_closest(orig, dirs, t_min=1e-3, t_max=1e9)


def _planar_departures(start: int, end: int, count: int, device: torch.device) -> Tensor:
    """Match the f32 ray indices in src/rt/radio_map_solvers/{cuda/,}planar.rs.

    The fused lattice uses midpoints along y. The general Fibonacci sampler
    used by the angle-dependent solver instead includes both poles along z.
    """
    index = torch.arange(start, end, dtype=torch.float32, device=device)
    y = 1.0 - 2.0 * (index + 0.5) * (1.0 / count)
    radius = torch.sqrt((1.0 - y.square()).clamp_min(0))
    phi = index * 2.399_963_1
    return torch.stack((radius * phi.cos(), y, radius * phi.sin()), dim=-1)
