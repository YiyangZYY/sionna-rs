"""Retrace selected links using Sionna RT 2.2.1's synthetic TX weighting.

A zero gain can be an antenna null or an obstruction. Recheck visibility
on every changed row, including rows that previously had zero power.
"""

from collections.abc import Mapping
from copy import copy, deepcopy

import torch

from ..radio_devices.transmitter_config import _tensor
from ..utils.reflected_wedges import _planes
from ..utils.wedges import wedges
from ..radio_map_solvers.precoding import _complex_weights
from ..radio_map_solvers.radio_map_solver import RadioMapSolver, _los_tiles
from ..radio_map_solvers.transmitter_batches import transmitter_batches


def _freeze_array(array):
    if array is None:
        return None
    frozen = copy(array)
    frozen.normalized_positions = array.normalized_positions.detach().clone()
    return frozen


def _freeze_materials(scene):
    """Keep shared materials shared within the snapshot, including fitted tensors."""
    materials = scene.material_per_object
    unique = {id(mat): mat for mat in materials.values() if mat is not None}
    # A fitted scalar can be a non-leaf tensor, which torch cannot deepcopy.
    detached = {
        id(t): t.detach().clone()
        for mat in unique.values()
        for t in vars(mat).values() if isinstance(t, torch.Tensor)
    }
    frozen = deepcopy(unique, detached)
    for mat in frozen.values():
        # The sweep stays at the preparation frequency. Never consult the
        # live scene or a callback whose inputs may have changed since.
        mat._frequency_update_callback = None
    return {oid: frozen.get(id(mat)) for oid, mat in materials.items()}


class RetraceSnapshot:
    """Hold the prepared BVH and independent antenna settings for editable rows."""

    def __init__(self, scene, beam, grid, options):
        frozen = copy(scene)
        # Keep the original index on geometry edits (Scene replaces its BVH).
        # Guard against in-place edits to the shared low-level tensors too.
        self._versions = self._bvh_versions(frozen)
        if self._versions is None:
            frozen._bvh = deepcopy(scene.bvh)
        self._options = None
        if options["max_depth"] > 0:
            frozen._scene_objects = scene.objects
            frozen._material_per_object = _freeze_materials(scene)
            if options.get("diffraction"):
                # Freeze the same world-space edges as the retained BVH.
                frozen._prepared_wedges = wedges(scene, edge_diffraction=options.get("edge_diffraction", False))
            if options.get("reflected_diffraction"):
                frozen._prepared_planes = _planes(scene)
            self._options = dict(options)
            for key in ("center", "orientation", "size", "cell_size"):
                self._options[key] = getattr(grid, key).detach().clone()
        frozen._transmitters = {}
        frozen.rx_array = _freeze_array(scene.rx_array)
        arrays = {}
        for name, tx in scene.transmitters.items():
            device = copy(tx)
            device.power_dbm = tx.power_dbm.detach().clone()
            device.position = tx.position.detach().clone()
            device.orientation = tx.orientation.detach().clone()
            array = tx.array if tx.array is not None else scene.tx_array
            if array not in arrays:
                arrays[array] = _freeze_array(array)
            device.array = arrays[array]
            frozen._transmitters[name] = device
        self.scene = frozen
        if isinstance(beam, Mapping):
            self.beam = {k: _complex_weights(scene, v).detach().clone() for k, v in beam.items()}
        elif isinstance(beam, torch.Tensor):
            self.beam = dict(zip(frozen.transmitters, beam.detach().clone(), strict=True))
        else:
            self.beam = beam

    @staticmethod
    def _bvh_versions(scene):
        versions = {}
        for i, table in enumerate((scene.bvh, scene.bvh.get("_cpu", {}))):
            for key, tensor in table.items():
                if isinstance(tensor, torch.Tensor):
                    if tensor.is_inference():
                        return None  # Inference tensors have no version counter.
                    versions[i, key] = (id(tensor), tensor._version)
        return versions

    def _sampled(self, summary, grid, global_rows, positions, batch, devices, beam, rows, cache, keys):
        """The planar solver needs a whole grid per active sector batch."""
        solver = RadioMapSolver()
        names = list(devices)
        for start in range(0, len(names), batch):
            selected = names[start:start + batch]
            part = copy(self.scene)
            part._transmitters = {name: devices[name] for name in selected}
            weights = {name: beam[name] for name in selected} if isinstance(beam, Mapping) else beam
            result = solver(part, precoding_vec=weights, output="full", **self._options)
            local = global_rows.new_tensor([rows[name] for name in selected])
            ids = global_rows.index_select(0, local)
            positions.index_copy_(0, ids, result.tx_positions)
            powers = grid.tx_powers.index_select(0, local)[:, None]
            gain = result.path_gain.flatten(1)
            summary.add_ordered_tile(gain * powers, ids, slice(None))
            pending = cache.reserve(selected, keys)
            cache.fill(pending, slice(None), gain)
            cache.publish(pending)

    @staticmethod
    def _reuse(summary, grid, global_rows, positions, batch, step, cached):
        """Merge hits in scene order. Only the temporary power tile may be mutated."""
        cells = grid.path_gain[0].numel()
        for start in range(0, len(cached), batch):
            chunk = cached[start:start + batch]
            local = global_rows.new_tensor([i for i, _, _ in chunk])
            ids = global_rows.index_select(0, local)
            positions.index_copy_(0, ids, torch.stack([pos for _, pos, _ in chunk]))
            powers = grid.tx_powers.index_select(0, local)[:, None]
            for offset in range(0, cells, step):
                tile = slice(offset, offset + step)
                gain = torch.stack([layer[tile] for _, _, layer in chunk])
                summary.add_ordered_tile(gain.mul_(powers), ids, tile)

    def accumulate(self, summary, grid, global_rows, positions, batch, step, *,
                   moved, yaw, tilt, beams, cache):
        """Merge changed rows in bounded tiles. Return their local row numbers."""
        if self._versions is not None and self._versions != self._bvh_versions(self.scene):
            raise RuntimeError("Prepared BVH changed in place. Rebuild the scene and sweep.")
        changed = moved.keys() | yaw.keys() | tilt.keys() | beams.keys()
        groups = {False: {}, True: {}}
        rows = {}
        keys, cached = {}, []
        for i, name in enumerate(grid.tx_names):
            if name not in changed:
                continue
            device = copy(self.scene.get(name))
            if name in moved:
                xyz = _tensor(self.scene, moved[name], "position")
                if xyz.shape != (3,):
                    raise ValueError("Each position must contain three coordinates in metres")
                device.position = xyz
            if name in yaw or name in tilt:
                angles = device.orientation.clone()
                for axis, updates in enumerate((yaw, tilt)):
                    if name in updates:
                        value = _tensor(self.scene, updates[name], "angle")
                        if value.ndim:
                            raise ValueError("Each antenna angle must be a scalar in degrees")
                        angles[axis] = value.deg2rad()
                device.orientation = angles
            rows[name] = i
            keys[name] = cache.key(self.scene, device, beams)
            layer = cache.lookup(keys[name])
            if layer is None:
                groups[name in beams][name] = device
            else:
                cached.append((i, device.position, layer))

        if cached:
            self._reuse(summary, grid, global_rows, positions, batch, step, cached)
            cached.clear()
            del layer

        centers = grid.cell_centers.reshape(-1, 3)
        for override, devices in groups.items():
            if not devices:
                continue
            beam = beams if override else self.beam
            if self._options is not None:
                self._sampled(summary, grid, global_rows, positions, batch, devices, beam, rows, cache, keys)
                continue
            part = copy(self.scene)
            part._transmitters = devices
            arrays = [tx.array for tx in devices.values()]
            if isinstance(beam, Mapping):
                beam = {name: beam[name] for name in devices}
            local = global_rows.new_tensor([rows[name] for name in devices])
            for array, txs, indices, weights in transmitter_batches(part, arrays, beam, batch, False):
                selected = local.index_select(0, indices)
                ids = global_rows.index_select(0, selected)
                origins = torch.stack([tx.position.to(centers) for tx in txs])
                positions.index_copy_(0, ids, origins)
                powers = grid.tx_powers.index_select(0, selected)[:, None]
                pending = cache.reserve([tx.name for tx in txs], keys)
                for tile, gain in _los_tiles(part, array, txs, origins, centers, weights, step):
                    summary.add_ordered_tile(gain * powers, ids, tile)
                    cache.fill(pending, tile, gain)
                cache.publish(pending)
        return list(rows.values())
