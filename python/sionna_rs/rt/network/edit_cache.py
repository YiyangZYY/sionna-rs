"""Bounded reuse of Sionna RT path-gain layers within one prepared deployment."""

from collections import OrderedDict

import torch

from ..radio_map_solvers.precoding import _complex_weights


class EditCache:
    """Keep complete, independently allocated sector layers on the grid device."""

    def __init__(self, grid, limit):
        self._row = grid.path_gain[0].flatten()
        self._width = self._row.numel() * self._row.element_size()
        # Bound host metadata as well as device storage on tiny grids.
        self.capacity = min(512, limit // self._width)
        self._layers = OrderedDict()

    @property
    def nbytes(self):
        return len(self._layers) * self._width

    def clear(self):
        self._layers.clear()

    def key(self, scene, tx, beams):
        """Copy only the effective pose and any beam override, never map data."""
        if not self.capacity:
            return None
        parts = [tx.position, tx.orientation]
        if tx.name in beams:
            weight = _complex_weights(scene, beams[tx.name])
            if weight.shape != (tx.array.num_ant,):
                raise ValueError(f"precoding_vec for {tx.name!r} must have shape [{tx.array.num_ant}]")
            parts.append(torch.view_as_real(weight.resolve_conj()).flatten())
        # A value key also catches edits made via a NumPy view or an inference tensor.
        return tx.name, torch.cat(parts).detach().cpu().numpy().tobytes()

    def lookup(self, key):
        layer = self._layers.get(key)
        if layer is not None:
            self._layers.move_to_end(key)
        return layer

    def reserve(self, names, keys):
        """Evict before allocating replacement storage. Publish only finished layers."""
        selected = names[:self.capacity]
        while len(self._layers) + len(selected) > self.capacity:
            self._layers.popitem(last=False)
        return {keys[name]: torch.empty_like(self._row) for name in selected}

    @staticmethod
    def fill(layers, tile, gains):
        for i, layer in enumerate(layers.values()):
            layer[tile].copy_(gains[i])

    def publish(self, layers):
        self._layers.update(layers)
        layers.clear()
