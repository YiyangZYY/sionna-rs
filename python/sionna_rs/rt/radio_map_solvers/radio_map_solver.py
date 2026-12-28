"""Radio map solver backed by the Rust + CUDA BVH ray tracer.

Follows `RadioMapSolver` in Sionna RT 2.2.1's
`sionna/rt/radio_map_solvers/radio_map_solver.py`.
"""

from __future__ import annotations

import warnings

import torch
from torch import Tensor

from sionna_rs._ops.rt import radio_map_solvers as _radio_map_ops
from sionna_rs.rt.antenna_pattern import IsoPattern
from sionna_rs.rt.constants import PI
from sionna_rs.rt.radio_map_solvers.mesh_radio_map import MeshRadioMap
from sionna_rs.rt.radio_map_solvers.planar_radio_map import PlanarRadioMap
from sionna_rs.rt.radio_map_solvers.precoding import precoded_gain, precoding_weights
from sionna_rs.rt.radio_materials.radio_material import (
    RadioMaterial,
    complex_relative_permittivity,
    itu_coefficients_single_layer_slab,
)
from sionna_rs.rt.utils.fibonacci import fibonacci_lattice
from sionna_rs.rt.utils.geometry import rotation_matrix, theta_phi_from_unit_vec


def _eval_antenna_power_gain(
    antenna_pattern,
    to_world: Tensor | None,
    k_world: Tensor,
) -> Tensor:
    """Evaluate polarization-averaged scalar antenna power gain `mean(|c_theta|^2 + |c_phi|^2)`."""
    if isinstance(antenna_pattern, IsoPattern):
        return torch.ones(k_world.shape[:-1], dtype=k_world.dtype, device=k_world.device)
    k_local = (
        k_world
        if to_world is None
        else torch.matmul(to_world.transpose(-1, -2), k_world.unsqueeze(-1)).squeeze(-1)
    )
    theta, phi = theta_phi_from_unit_vec(k_local)
    patterns = antenna_pattern.patterns
    gain = torch.zeros(k_world.shape[:-1], dtype=k_world.dtype, device=k_world.device)
    for pat in patterns:
        c_th, c_ph = pat(theta, phi)
        gain = gain + (c_th.real ** 2 + c_th.imag ** 2 + c_ph.real ** 2 + c_ph.imag ** 2)
    return gain / float(len(patterns))


class RadioMapSolver:
    """Computes planar or mesh radio maps using the Rust + CUDA BVH engine."""

    def __call__(
        self,
        scene,
        measurement_surface=None,
        center: list[float] | Tensor | None = None,
        orientation: list[float] | Tensor | None = None,
        size: list[float] | Tensor | None = None,
        cell_size: tuple[float, float] | list[float] | Tensor = (10.0, 10.0),
        samples_per_tx: int = 100_000,
        max_depth: int = 3,
        los: bool = True,
        specular_reflection: bool = True,
        diffuse_reflection: bool = False,
        refraction: bool = True,
        precoding_vec: Tensor | tuple[Tensor, Tensor] | list[Tensor] | None = None,
        seed: int = 42,
        *,
        tx_batch_size: int | None = None,
    ) -> PlanarRadioMap | MeshRadioMap:
        """Compute a planar or mesh radio map for all transmitters in `scene`.

        Planar maps support LoS and specular reflection. Mesh maps
        support LoS only (`max_depth=0`). The deterministic Fibonacci lattice
        is independent of `seed`, which is reserved for compatibility.

        `tx_batch_size` limits the transmitters in each ray and cell query.
        The returned map keeps all transmitters in scene order. Compute SINR
        and association on the complete map so other batches still interfere.

        For LoS maps, `precoding_vec` accepts real or complex floating-point
        weights, or a pair of real and imaginary tensors. Use shape
        `[num_tx_ant]` for a shared beam or `[num_tx, num_tx_ant]` for one
        beam per transmitter in scene order. Ports are grouped by polarization.
        Weights are used as supplied, without normalization or conjugation.
        With `None`, only the element pattern contributes to the TX gain.
        """
        if tx_batch_size is not None and (type(tx_batch_size) is not int or tx_batch_size <= 0):
            raise ValueError("tx_batch_size must be a positive integer")
        if diffuse_reflection:
            raise NotImplementedError("RadioMapSolver does not support diffuse_reflection")
        if precoding_vec is not None and (not los or (max_depth > 0 and (specular_reflection or refraction))):
            raise NotImplementedError("precoding_vec requires LoS only. Set los=True and max_depth=0.")
        if measurement_surface is not None and max_depth > 0 and (specular_reflection or refraction):
            raise NotImplementedError("Mesh radio maps support LoS only. Set max_depth=0.")
        if len(scene.transmitters) == 0:
            raise ValueError("Scene must contain at least one transmitter")
        if scene.tx_array is None:
            raise ValueError("Scene `tx_array` must be set before calling RadioMapSolver")
        if refraction and max_depth > 0 and samples_per_tx > 0 and scene.objects:
            if not specular_reflection:
                raise NotImplementedError("RadioMapSolver cannot accumulate refracted paths")
            warnings.warn(
                "RadioMapSolver omits refracted paths. Only the requested LoS and "
                "specular contributions are included.", UserWarning, stacklevel=2,
            )
        weights = None
        if precoding_vec is not None:
            weights = precoding_weights(scene, precoding_vec)
        elif scene.tx_array.num_ant > 1:
            warnings.warn(
                "RadioMapSolver uses the element pattern only. The map omits coherent "
                "transmit array gain and cannot predict beamforming coverage.",
                UserWarning, stacklevel=2,
            )

        dtype = scene.dtype
        device = scene.device

        if measurement_surface is not None:
            rmap: PlanarRadioMap | MeshRadioMap = MeshRadioMap(scene, measurement_surface)
        else:
            if center is None or size is None:
                # Default to scene bounding box (or 100x100 m centered at origin if empty)
                if len(scene.objects) > 0:
                    mins = torch.stack([o.bounding_box()[0] for o in scene.objects.values()], dim=0).amin(dim=0)
                    maxs = torch.stack([o.bounding_box()[1] for o in scene.objects.values()], dim=0).amax(dim=0)
                    c_default = torch.stack([(mins[0] + maxs[0]) * 0.5, (mins[1] + maxs[1]) * 0.5, torch.tensor(1.5, dtype=dtype, device=device)])
                    s_default = torch.stack([(maxs[0] - mins[0]).clamp_min(10.0), (maxs[1] - mins[1]).clamp_min(10.0)])
                else:
                    c_default = torch.tensor([0.0, 0.0, 1.5], dtype=dtype, device=device)
                    s_default = torch.tensor([100.0, 100.0], dtype=dtype, device=device)
                center_t = c_default if center is None else torch.as_tensor(center, dtype=dtype, device=device)
                size_t = s_default if size is None else torch.as_tensor(size, dtype=dtype, device=device)
            else:
                center_t = torch.as_tensor(center, dtype=dtype, device=device)
                size_t = torch.as_tensor(size, dtype=dtype, device=device)
            ori_t = (
                torch.zeros(3, dtype=dtype, device=device)
                if orientation is None
                else torch.as_tensor(orientation, dtype=dtype, device=device)
            )
            cs_t = torch.as_tensor(cell_size, dtype=dtype, device=device)
            rmap = PlanarRadioMap(scene, center_t, ori_t, size_t, cs_t)

        transmitters = list(scene.transmitters.values())
        step = tx_batch_size or len(transmitters)
        output = rmap.path_gain.flatten(1)
        for start in range(0, len(transmitters), step):
            rows = slice(start, start + step)
            self._solve_batch(
                scene, rmap, transmitters[rows], output[rows],
                weights=None if weights is None else weights[rows],
                los=los, samples_per_tx=samples_per_tx, max_depth=max_depth,
                specular_reflection=specular_reflection, refraction=refraction,
            )
        return rmap

    def _solve_batch(
        self, scene, rmap, tx_list, pg_flat: Tensor, *,
        weights: Tensor | None, los: bool, samples_per_tx: int, max_depth: int,
        specular_reflection: bool, refraction: bool,
    ) -> None:
        dtype, device = scene.dtype, scene.device
        tx_array, rx_array = scene.tx_array, scene.rx_array
        wavelength = scene.wavelength
        centers_flat = rmap.cell_centers.reshape(-1, 3)
        num_cells = centers_flat.shape[0]

        # 1. Exact LoS contribution via single batched Rust+CUDA BVH any-hit query.
        if los:
            num_tx = len(tx_list)
            tx_pos_all = torch.stack(
                [tx.position.to(dtype=dtype, device=device) for tx in tx_list], dim=0
            )  # [T, 3]

            diff = centers_flat.unsqueeze(0) - tx_pos_all.unsqueeze(1)  # [T, C, 3]
            dist = torch.linalg.norm(diff, dim=-1).clamp_min(1e-6)      # [T, C]
            dirs = diff / dist.unsqueeze(-1)                            # [T, C, 3]

            if scene.bvh["tri_v0"].shape[0] > 0:
                # Passing unnormalized `diff` with `t_max = 1.0 - 1e-4` tests the exact
                # segment (tx -> cell_center) in a single early-exit any-hit BVH traversal.
                origs = tx_pos_all.unsqueeze(1).expand(num_tx, num_cells, 3).reshape(-1, 3)
                blocked = scene.trace_occluded(
                    origs, diff.reshape(-1, 3), t_min=1e-4, t_max=1.0 - 1e-4
                ).reshape(num_tx, num_cells)
            else:
                blocked = torch.zeros((num_tx, num_cells), dtype=torch.bool, device=device)

            # Batched TX & RX scalar power gains (skip rotation_matrix for IsoPattern)
            if weights is not None:
                tx_gain = precoded_gain(tx_array, tx_list, dirs, weights)
            elif isinstance(tx_array.antenna_pattern, IsoPattern):
                tx_gain = torch.ones((num_tx, num_cells), dtype=dtype, device=device)
            else:
                tx_rot_all = torch.stack(
                    [rotation_matrix(tx.orientation.to(dtype=dtype, device=device)) for tx in tx_list],
                    dim=0,
                )  # [T, 3, 3]
                tx_rot_exp = tx_rot_all.unsqueeze(1).expand(num_tx, num_cells, 3, 3)
                tx_gain = _eval_antenna_power_gain(tx_array.antenna_pattern, tx_rot_exp, dirs)
            if rx_array is not None and not isinstance(rx_array.antenna_pattern, IsoPattern):
                rx_gain = _eval_antenna_power_gain(rx_array.antenna_pattern, None, -dirs)
            else:
                rx_gain = torch.ones((num_tx, num_cells), dtype=dtype, device=device)

            friis = (wavelength / (4.0 * PI * dist)) ** 2 * tx_gain * rx_gain
            pg_flat.copy_(friis.masked_fill(blocked, 0.0))

        # 2. Multi-bounce specular reflection / refraction contributions on PlanarRadioMap via BVH.
        if (
            isinstance(rmap, PlanarRadioMap)
            and max_depth > 0
            and (specular_reflection or refraction)
            and scene.bvh["tri_v0"].shape[0] > 0
            and samples_per_tx > 0
        ):
            self._shoot_and_accumulate_planar(
                scene,
                rmap,
                pg_flat,
                tx_list,
                samples_per_tx=samples_per_tx,
                max_depth=max_depth,
                specular_reflection=specular_reflection,
                refraction=refraction,
            )

    def _shoot_and_accumulate_planar(
        self,
        scene,
        rmap: PlanarRadioMap,
        pg_flat: Tensor,
        tx_list,
        *,
        samples_per_tx: int,
        max_depth: int,
        specular_reflection: bool,
        refraction: bool,
    ) -> None:
        dtype = scene.dtype
        device = scene.device
        wavelength = scene.wavelength
        frequency = scene.frequency
        tx_array = scene.tx_array
        num_tx_pol = len(tx_array.antenna_pattern.patterns)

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
            # Fused Rust/CUDA multi-bounce megakernel with on-chip Fibonacci generation
            # and 4096-bucket sink scatter_add_ (zero orig/dir VRAM allocation, zero CPU sync).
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
            if is_iso:
                power = None
            else:
                dirs0 = fibonacci_lattice(samples_per_tx, dtype=dtype, device=device)
                tx_rots = torch.stack(
                    [rotation_matrix(tx.orientation.to(dtype=dtype, device=device)) for tx in tx_list],
                    dim=0,
                )  # [T, 3, 3]
                power = _eval_antenna_power_gain(
                    tx_array.antenna_pattern,
                    tx_rots.unsqueeze(1).expand(num_tx, samples_per_tx, 3, 3),
                    dirs0.unsqueeze(0).expand(num_tx, samples_per_tx, 3),
                )
            num_cells = nx * ny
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
            pg_pad.scatter_add_(
                1,
                cells.reshape(num_tx, -1).long(),
                contribs.reshape(num_tx, -1).to(dtype=dtype),
            )
            pg_flat.add_(pg_pad[:, :num_cells])
            return

        dirs0 = fibonacci_lattice(samples_per_tx, dtype=dtype, device=device)  # [N, 3]
        for t_idx, tx in enumerate(tx_list):
            orig = tx.position.to(dtype=dtype, device=device).unsqueeze(0).expand(samples_per_tx, 3)
            dirs = dirs0.clone()
            tx_rot = rotation_matrix(tx.orientation.to(dtype=dtype, device=device))

            # Initial ray power density weighted by TX antenna pattern
            power = _eval_antenna_power_gain(tx_array.antenna_pattern, tx_rot, dirs)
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
