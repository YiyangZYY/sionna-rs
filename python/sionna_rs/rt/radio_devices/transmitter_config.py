"""Batched transmitter changes for the Sionna RT 2.2.1-style scene registry.

Radio devices have no triangles. Changing their configuration or membership
leaves the scene's geometry and BVH untouched.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch

from ..antenna_array import AntennaArray
from ..constants import DEFAULT_TRANSMIT_POWER_DBM
from ..utils.misc import dbm_to_watt
from .transmitter import Transmitter


def _tensor(scene, value, name):
    # Keep tensor inputs on the autograd graph, including a list of trainable rows.
    if isinstance(value, torch.Tensor):
        t = value
    elif isinstance(value, (tuple, list)) and any(isinstance(x, torch.Tensor) for x in value):
        t = torch.stack([torch.as_tensor(x, device=scene.device) for x in value])
    else:
        t = torch.as_tensor(np.asarray(value))
    if t.is_complex() or t.dtype == torch.bool:
        raise ValueError(f"{name} must contain real numbers")
    t = t.to(dtype=scene.dtype, device=scene.device)
    # Muting a transmitter with -inf dBm is valid. Check the resulting watts.
    if not torch.isfinite(dbm_to_watt(t) if name == "powers_dbm" else t).all():
        raise ValueError(f"{name} must give finite physical values")
    return t


def _rows(scene, value, name, count):
    t = _tensor(scene, value, name)
    shape = (count,) if name == "powers_dbm" else (count, 3)
    if t.shape == shape[1:]:
        t = t.expand(shape)
    if t.shape != shape:
        raise ValueError(f"{name} must have shape {shape} or {shape[1:]}")
    # Materialize a broadcast once so editing one site's value cannot affect another.
    return t.clone().unbind()


def _names(scene, names, count):
    if names is None:
        return list(scene._transmitters) if count is None else [f"tx{i}" for i in range(count)]
    if isinstance(names, str):
        names = [names]
    elif not isinstance(names, Sequence):
        raise TypeError("names must be a string or a sequence of transmitter names")
    if count is not None and len(names) != count:
        raise ValueError("names and positions must have the same number of rows")
    if any(not isinstance(name, str) or not name.strip() for name in names):
        raise ValueError("transmitter names must be nonempty strings")
    if len(set(names)) != len(names):
        raise ValueError("transmitter names must be unique")
    for name in names:
        item = scene.get(name)
        if item is None and count is None:
            raise ValueError(f"Unknown transmitter {name!r}")
        if item is not None and not isinstance(item, Transmitter):
            raise ValueError(f"Name {name!r} is already used by another item in the scene")
    return names


def snapshot(tx):
    """Keep the original tensors and their gradient history for rollback."""
    return tx.position, tx.orientation, tx.velocity, tx.power_dbm, tx.array


def restore(tx, state):
    tx.position, tx.orientation, tx.velocity, tx.power_dbm, tx.array = state


def configure(scene, names, positions, powers_dbm, orientations, velocities, arrays, *, replace):
    """Validate the entire request before touching an existing transmitter."""
    fields = {}
    count = None
    if replace:
        if positions is None:
            raise ValueError("positions are required when replacing transmitters")
        pos = _tensor(scene, positions, "positions")
        if pos.ndim != 2 or pos.shape[1] != 3:
            raise ValueError("positions must have shape [T, 3]")
        count = pos.shape[0]
        fields["position"] = pos.clone().unbind()
        if powers_dbm is None:
            powers_dbm = DEFAULT_TRANSMIT_POWER_DBM
        if orientations is None:
            orientations = (0., 0., 0.)
        if velocities is None:
            velocities = (0., 0., 0.)

    names = _names(scene, names, count)
    count = len(names)
    if not replace and positions is not None:
        fields["position"] = _rows(scene, positions, "positions", count)
    if powers_dbm is not None:
        fields["power_dbm"] = _rows(scene, powers_dbm, "powers_dbm", count)
    if orientations is not None:
        fields["orientation"] = _rows(scene, orientations, "orientations", count)
    if velocities is not None:
        fields["velocity"] = _rows(scene, velocities, "velocities", count)
    if replace or arrays is not None:
        if arrays is None or isinstance(arrays, AntennaArray):
            arrays = [arrays] * count
        if not isinstance(arrays, Sequence) or len(arrays) != count:
            raise ValueError("arrays must contain one entry per transmitter")
        if any(a is not None and not isinstance(a, AntennaArray) for a in arrays):
            raise TypeError("arrays must contain AntennaArray instances or None")
        fields["array"] = arrays

    # Preserve references to retained sites. Publish a new ordering only once
    # every constructor and setter has succeeded.
    registry = {}
    previous = []
    try:
        for i, name in enumerate(names):
            values = {field: rows[i] for field, rows in fields.items()}
            tx = scene._transmitters.get(name)
            if tx is None:
                tx = Transmitter(name, dtype=scene.dtype, device=scene.device, **values)
            else:
                previous.append((tx, snapshot(tx)))
                for field, value in values.items():
                    setattr(tx, field, value)
            registry[name] = tx
    except BaseException:
        for tx, state in previous:
            restore(tx, state)
        raise
    if replace:
        scene._transmitters = registry
