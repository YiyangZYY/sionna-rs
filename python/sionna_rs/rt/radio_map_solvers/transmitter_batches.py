"""Partition a Sionna RT-style scene by array, process rank and TX batch."""

from collections.abc import Mapping

import torch

from sionna_rs.rt.radio_map_solvers.precoding import default_beam, named_weights, precoding_weights


def transmitter_batches(scene, arrays, precoding_vec, batch_size, distributed, *, shard=(0, 1)):
    """Group by array identity, retaining global indices for maps and ties."""
    rank, world = shard
    if distributed:
        import torch.distributed as dist

        if not dist.is_available() or not dist.is_initialized():
            raise RuntimeError("Distributed coverage requires an initialized process group")
        rank, world = dist.get_rank(), dist.get_world_size()

    sites = scene.transmitters
    txs = list(sites.values())
    named = isinstance(precoding_vec, Mapping)
    common = None
    if named:
        if set(precoding_vec) != set(sites):
            raise ValueError("precoding_vec must provide a beam for every transmitter name and no others")
    elif isinstance(precoding_vec, str):
        if precoding_vec != "element":
            raise ValueError("The only string accepted for precoding_vec is 'element'")
    elif precoding_vec is not None:
        common = precoding_weights(scene, precoding_vec, arrays)

    groups = {}
    for i, array in enumerate(arrays):
        groups.setdefault(array, []).append(i)

    for array, rows in groups.items():
        uniform = default_beam(scene, array) if precoding_vec is None else None
        # Validate all named beams on every rank before the collective.
        group_weights = None
        if named:
            group_weights = named_weights(scene, precoding_vec, [txs[i] for i in rows], array)
        local = [j for j, i in enumerate(rows) if i % world == rank]
        for start in range(0, len(local), batch_size):
            offsets = local[start:start + batch_size]
            selected = [rows[j] for j in offsets]
            indices = torch.tensor(selected, dtype=torch.long, device=scene.device)
            weights = None
            if uniform is not None:
                weights = uniform.expand(len(selected), -1)
            elif group_weights is not None:
                weights = group_weights.index_select(0, indices.new_tensor(offsets))
            elif common is not None:
                weights = common.index_select(0, indices)
            yield array, [txs[i] for i in selected], indices, weights
