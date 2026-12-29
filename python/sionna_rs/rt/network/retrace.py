"""Retrace selected direct links using Sionna RT 2.2.1's synthetic TX weighting.

A zero gain can be an antenna null or an obstruction. Recheck visibility
on every changed row, including rows that previously had zero power.
"""

from collections.abc import Mapping
from copy import copy

import torch

from ..radio_devices.transmitter_config import _tensor
from ..radio_map_solvers.precoding import _complex_weights
from ..radio_map_solvers.radio_map_solver import _los_tiles
from ..radio_map_solvers.transmitter_batches import transmitter_batches


def _freeze_array(array):
    if array is None:
        return None
    frozen = copy(array)
    frozen.normalized_positions = array.normalized_positions.detach().clone()
    return frozen


class DirectSnapshot:
    """Hold the prepared BVH and independent antenna settings for editable rows."""

    def __init__(self, scene, beam):
        frozen = copy(scene)
        frozen._transmitters = {}
        frozen.rx_array = _freeze_array(scene.rx_array)
        arrays = {}
        for name, tx in scene.transmitters.items():
            device = copy(tx)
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

    def accumulate(self, summary, grid, global_rows, positions, batch, step, *,
                   moved, yaw, tilt, beams):
        """Merge changed rows in bounded tiles. Return their local row numbers."""
        changed = moved.keys() | yaw.keys() | tilt.keys() | beams.keys()
        groups = {False: {}, True: {}}
        rows = {}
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
            groups[name in beams][name] = device
            rows[name] = i

        centers = grid.cell_centers.reshape(-1, 3)
        for override, devices in groups.items():
            if not devices:
                continue
            part = copy(self.scene)
            part._transmitters = devices
            arrays = [tx.array for tx in devices.values()]
            beam = beams if override else self.beam
            if isinstance(beam, Mapping):
                beam = {name: beam[name] for name in devices}
            local = global_rows.new_tensor([rows[name] for name in devices])
            for array, txs, indices, weights in transmitter_batches(part, arrays, beam, batch, False):
                selected = local.index_select(0, indices)
                ids = global_rows.index_select(0, selected)
                origins = torch.stack([tx.position.to(centers) for tx in txs])
                positions.index_copy_(0, ids, origins)
                powers = grid.tx_powers.index_select(0, selected)[:, None]
                for tile, gain in _los_tiles(part, array, txs, origins, centers, weights, step):
                    summary.add_ordered_tile(gain * powers, ids, tile)
        return list(rows.values())
