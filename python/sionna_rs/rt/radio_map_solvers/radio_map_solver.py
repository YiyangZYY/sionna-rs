"""Radio map solver backed by the Rust + CUDA BVH ray tracer.

Follows `RadioMapSolver` in Sionna RT 2.2.1's
`sionna/rt/radio_map_solvers/radio_map_solver.py`.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal
import warnings

import torch
from torch import Tensor

from sionna_rs.rt.antenna_pattern import IsoPattern
from sionna_rs.rt.constants import PI
from sionna_rs.rt.radio_map_solvers.angular_specular import accumulate_angular_specular
from sionna_rs.rt.radio_map_solvers.budget import estimate_coverage
from sionna_rs.rt.radio_map_solvers.diffraction import diffraction_gain
from sionna_rs.rt.radio_map_solvers.mesh_radio_map import MeshRadioMap
from sionna_rs.rt.radio_map_solvers.planar_radio_map import PlanarRadioMap
from sionna_rs.rt.radio_map_solvers.coverage import CoverageAccumulator
from sionna_rs.rt.radio_map_solvers.coverage_map import CoverageMap
from sionna_rs.rt.radio_map_solvers.precoding import element_gain, precoded_gain, tx_rotations
from sionna_rs.rt.radio_map_solvers.specular import shoot_and_accumulate_planar
from sionna_rs.rt.radio_map_solvers.transmitter_batches import transmitter_batches
from sionna_rs.rt.utils.reflected_wedges import _TREE_THRESHOLD, _planes
from sionna_rs.rt.utils.wedges import wedges


def _measurement_grid(scene, measurement_surface, center, orientation, size, cell_size):
    dtype = scene.dtype
    device = scene.device

    if measurement_surface is not None:
        return MeshRadioMap(scene, measurement_surface)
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
    return PlanarRadioMap(scene, center_t, ori_t, size_t, cs_t)


def _los_tiles(scene, array, sites, positions, centers, weights, step, *, los=True, geometry=None, planes=None):
    """Compute geometry per batch and trace bounded groups of cell centers."""
    rotations = None
    if los and (weights is not None or not isinstance(array.antenna_pattern, IsoPattern)):
        rotations = tx_rotations(sites, positions)
    for start in range(0, len(centers), step):
        tile = slice(start, start + step)
        value = _los_gain(scene, array, rotations, positions, centers[tile], weights) if los else 0.
        if geometry is not None:
            value = value + diffraction_gain(scene, geometry, array, sites, centers[tile], weights, planes)
        yield tile, value


def _los_gain(scene, tx_array, rotations, tx_pos_all, centers_flat, weights):
    """Friis at cell centers, with exact segment occlusion from the shared BVH."""
    num_tx, num_cells = len(tx_pos_all), len(centers_flat)
    dtype, device = scene.dtype, scene.device
    wavelength, rx_array = scene.wavelength, scene.rx_array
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
        tx_gain = precoded_gain(tx_array, rotations, dirs, weights)
    elif isinstance(tx_array.antenna_pattern, IsoPattern):
        tx_gain = torch.ones((num_tx, num_cells), dtype=dtype, device=device)
    else:
        tx_rot_exp = rotations.unsqueeze(1).expand(num_tx, num_cells, 3, 3)
        tx_gain = element_gain(tx_array.antenna_pattern, tx_rot_exp, dirs)
    if rx_array is not None and not isinstance(rx_array.antenna_pattern, IsoPattern):
        rx_gain = element_gain(rx_array.antenna_pattern, None, -dirs)
    else:
        rx_gain = torch.ones((num_tx, num_cells), dtype=dtype, device=device)

    friis = (wavelength / (4.0 * PI * dist)) ** 2 * tx_gain * rx_gain
    return friis.masked_fill(blocked, 0.0)


class RadioMapSolver:
    """Computes planar or mesh radio maps using the Rust + CUDA BVH engine."""

    def estimate(self, scene, *, size, cell_size=(10., 10.), memory_budget=None,
                 tx_batch_size=None, cell_batch_size=None):
        """Estimate planar direct coverage in bytes, excluding the scene and runtime reserves."""
        return estimate_coverage(scene, size=size, cell_size=cell_size, memory_budget=memory_budget,
                                 tx_batch_size=tx_batch_size, cell_batch_size=cell_batch_size)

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
        precoding_vec: (
            Tensor | tuple[Tensor, Tensor] | list[Tensor] | Mapping[str, Tensor] | Literal["element"] | None
        ) = None,
        seed: int = 42,
        *,
        tx_batch_size: int | None = None,
        cell_batch_size: int | None = None,
        output: Literal["full", "coverage"] = "full",
        distributed: bool = False,
        memory_budget: str | int | None = None,
        reflection_model: Literal["scalar", "jones"] = "scalar",
        transmission: bool = False,
        diffraction: bool = False,
        edge_diffraction: bool = False,
        reflected_diffraction: bool = False,
    ) -> PlanarRadioMap | MeshRadioMap | CoverageMap:
        """Compute a planar or mesh radio map for all transmitters in `scene`.

        For thin slabs set `transmission=True`, `refraction=True` and
        `specular_reflection=False`. To include both reflection and
        transmission on the same path, enable specular reflection and
        set `reflection_model="jones"`. The Jones model also supports
        `diffuse_reflection=True`. Set `refraction=False` when transmission
        is disabled. Each hit counts once toward `max_depth`. The solver
        follows every enabled branch, so cost can grow exponentially.
        Set `los=False` to exclude direct paths. Mesh maps support LoS only.
        With positive max_depth, diffraction=True adds single-wedge UTD
        power at cell centers. Include open mesh boundaries with
        edge_diffraction=True. Use reflected_diffraction=True for one
        mirror hit before or after a wedge. This requires diffraction,
        specular reflection and max_depth >= 2. With samples_per_tx=0
        it evaluates these paths without launching ordinary sampled rays.
        The launch lattice is deterministic. The seed controls only
        the random directions of diffuse reflections.

        `output="full"` returns per-site layers with gradients. With
        `output="coverage"`, reduce each batch immediately to the strongest
        site and interference under no_grad. Use `distributed=True` only for
        coverage, with an identical scene and grid on each process rank.

        `tx_batch_size` limits concurrent sites (default all for full maps,
        16 for coverage). `cell_batch_size` bounds LoS queries per site.
        Direct coverage reduces each tile immediately (default 4096 cells).
        Reflections and transmissions accumulate hits across a whole grid for the active sites.
        For planar coverage with max_depth=0, set memory_budget in bytes or
        MiB/GiB to size unspecified batches. This is a working-set estimate.
        The final output retains the original scene order.

        Beams may be a shared vector, a matrix of rows in scene order, a
        real/imaginary pair of tensors, or a mapping from TX names to vectors
        with site-specific port counts. Ports are polarization-major. Supplied
        weights are used as given. By default, each site uses equal in-phase
        weights of 1/sqrt(N) across its N ports, including both polarizations.
        Use `precoding_vec="element"` for the element pattern alone.
        Reflected beams require a planar grid. The scalar beam model uses a single
        polarization and fixed 45-degree reflectivity. Set
        `reflection_model="jones"` to propagate single- or dual-polarized
        fields through each surface at the actual angle of incidence.
        Jones reflection gradients cover beams, TX orientation and material
        parameters for fixed ray intersections and cell assignments.
        """
        for name, size_arg in (("tx_batch_size", tx_batch_size), ("cell_batch_size", cell_batch_size)):
            if size_arg is not None and (type(size_arg) is not int or size_arg <= 0):
                raise ValueError(f"{name} must be a positive integer")
        if memory_budget is not None:
            if output != "coverage" or max_depth != 0 or measurement_surface is not None or distributed:
                raise ValueError("memory_budget requires single-device planar coverage with max_depth=0")
            estimate = self.estimate(scene, size=size, cell_size=cell_size, memory_budget=memory_budget,
                                     tx_batch_size=tx_batch_size, cell_batch_size=cell_batch_size)
            tx_batch_size, cell_batch_size = estimate.tx_batch_size, estimate.cell_batch_size
        if output not in ("full", "coverage"):
            raise ValueError("output must be 'full' or 'coverage'")
        if reflection_model not in ("scalar", "jones"):
            raise ValueError("reflection_model must be 'scalar' or 'jones'")
        if not isinstance(distributed, bool) or (distributed and output != "coverage"):
            raise ValueError("distributed=True requires output='coverage'")
        if not isinstance(diffraction, bool) or not isinstance(edge_diffraction, bool):
            raise TypeError("diffraction and edge_diffraction must be bools")
        if edge_diffraction and not diffraction:
            raise ValueError("edge_diffraction requires diffraction=True")
        if not isinstance(reflected_diffraction, bool):
            raise TypeError("reflected_diffraction must be a bool")
        if reflected_diffraction and not (diffraction and specular_reflection and max_depth >= 2):
            raise ValueError("reflected_diffraction requires diffraction=True, "
                             "specular_reflection=True and max_depth >= 2")
        diffraction = diffraction and max_depth > 0
        if not isinstance(transmission, bool):
            raise TypeError("transmission must be a bool")
        if not isinstance(diffuse_reflection, bool):
            raise TypeError("diffuse_reflection must be a bool")
        if diffuse_reflection:
            if reflection_model != "jones":
                raise NotImplementedError("diffuse_reflection requires reflection_model='jones'")
            if type(seed) is not int:
                raise TypeError("seed must be an integer for diffuse_reflection")
        if transmission:
            if not refraction:
                raise ValueError("transmission=True requires refraction=True")
            if specular_reflection and reflection_model != "jones":
                raise ValueError("Set specular_reflection=False or use reflection_model='jones' "
                                 "for combined reflection and transmission")
        if transmission or diffuse_reflection:
            for name, value in (("max_depth", max_depth), ("samples_per_tx", samples_per_tx)):
                if type(value) is not int or value <= 0:
                    raise ValueError(f"Surface interactions require {name} to be a positive integer")
        reflections = max_depth > 0 and specular_reflection and samples_per_tx > 0
        legacy_refraction = refraction and max_depth > 0 and not transmission
        if reflection_model == "jones" and legacy_refraction:
            raise NotImplementedError("Jones reflections require refraction=False")
        explicit = precoding_vec is not None and not isinstance(precoding_vec, str)
        if explicit and (legacy_refraction or not (los or reflections or transmission or diffuse_reflection or diffraction)):
            raise NotImplementedError("precoding_vec requires LoS or specular paths with refraction=False")
        if measurement_surface is not None and max_depth > 0 and (specular_reflection or refraction or diffuse_reflection or diffraction):
            raise NotImplementedError("Mesh radio maps support LoS only. Set max_depth=0.")
        if len(scene.transmitters) == 0:
            raise ValueError("Scene must contain at least one transmitter")
        arrays = [tx.array if tx.array is not None else scene.tx_array for tx in scene.transmitters.values()]
        if any(array is None for array in arrays):
            raise ValueError("Set scene.tx_array or supply an array for every transmitter")
        uniform_reflections = (
            precoding_vec is None and reflections and bool(scene.objects)
            and any(array.num_ant > 1 for array in arrays)
        )
        if uniform_reflections and legacy_refraction:
            raise NotImplementedError(
                "The default multi-port beam requires refraction=False for reflected maps. "
                "Use max_depth=0 for LoS or precoding_vec='element' for the element pattern alone."
            )
        if reflection_model == "scalar" and reflections and (explicit or uniform_reflections) and any(
            len(array.antenna_pattern.patterns) != 1 for array in arrays
        ):
            raise NotImplementedError(
                "Scalar reflected precoding_vec requires single-polarized TX arrays. "
                "For dual polarization, use reflection_model='jones'."
            )
        if legacy_refraction and samples_per_tx > 0 and scene.objects:
            if not specular_reflection:
                raise NotImplementedError("Set transmission=True to trace refracted paths through thin slabs")
            warnings.warn(
                "RadioMapSolver omits refracted paths. Only the requested LoS and "
                "specular contributions are included.", UserWarning, stacklevel=2,
            )

        full = output == "full"
        with torch.set_grad_enabled(full and torch.is_grad_enabled()):
            rmap = _measurement_grid(scene, measurement_surface, center, orientation, size, cell_size)
            shape = rmap.cell_centers.shape[:-1]
            num_cells = rmap.cell_centers.numel() // 3
            step = tx_batch_size or (rmap.num_tx if full else 16)
            if full:
                layers = rmap.path_gain.flatten(1)
            else:
                summary = CoverageAccumulator(num_cells, dtype=scene.dtype, device=scene.device)
            centers = rmap.cell_centers.reshape(-1, 3)
            stream_tiles = not full and not (reflections or transmission or diffuse_reflection)
            cells = cell_batch_size or (4096 if stream_tiles or diffraction else max(1, num_cells))
            geometry = planes = None
            if diffraction:
                geometry = getattr(scene, "_prepared_wedges", None)
                if geometry is None:
                    geometry = wedges(scene, edge_diffraction=edge_diffraction)
                # Bound the number of visible paths evaluated by the field calculator.
                candidates = len(geometry.length)
                if reflected_diffraction:
                    planes = getattr(scene, "_prepared_planes", None)
                    if planes is None:
                        planes = _planes(scene)
                    if candidates * len(planes.equations) >= _TREE_THRESHOLD:
                        # Shared tree queries benefit from nearby cells. Mirror
                        # paths stream separately from the single-edge terms.
                        cells = min(cells, 32)
                    else:
                        candidates *= max(1, 2 * len(planes.equations))
                cells = min(cells, max(1, 65536 // max(1, candidates)))
            for array, txs, indices, beams in transmitter_batches(scene, arrays, precoding_vec, step, distributed):
                if not full:
                    powers = rmap.tx_powers.index_select(0, indices)[:, None]
                if not stream_tiles:
                    gain = centers.new_zeros((len(txs), num_cells))
                if los or diffraction:
                    positions = rmap.tx_positions.index_select(0, indices)
                    for tile, value in _los_tiles(
                        scene, array, txs, positions, centers, beams, cells, los=los, geometry=geometry, planes=planes,
                    ):
                        if stream_tiles:
                            summary.add_ordered_tile(value * powers, indices, tile)
                        else:
                            gain[:, tile] = value
                if stream_tiles:
                    continue
                if (transmission or diffuse_reflection) and scene.bvh["tri_v0"].shape[0] > 0:
                    accumulate_angular_specular(
                        scene, rmap, gain, txs, array, beams, samples_per_tx, max_depth,
                        polarized=True, reflection=reflections, transmission=transmission,
                        diffuse=diffuse_reflection, seed=seed,
                    )
                elif reflections and isinstance(rmap, PlanarRadioMap) and scene.bvh["tri_v0"].shape[0] > 0:
                    shoot_and_accumulate_planar(
                        scene, rmap, gain, txs, tx_array=array, weights=beams,
                        samples_per_tx=samples_per_tx, max_depth=max_depth,
                        refraction=refraction, reflection_model=reflection_model,
                    )
                if full:
                    layers.index_copy_(0, indices, gain)
                else:
                    summary.add(gain * powers, indices)
            if full:
                return rmap
            metrics = summary.finish(scene.thermal_noise_power, distributed=distributed)
            cell_vectors = None
            if isinstance(rmap, PlanarRadioMap):
                cell_vectors = rmap.to_world[:, :2].T * rmap.cell_size[:, None]
            return CoverageMap(
                rmap.tx_names, rmap.tx_positions, rmap.cell_centers,
                *(value.reshape(shape) for value in metrics), cell_vectors=cell_vectors,
                thermal_noise_power=scene.thermal_noise_power,
            )
