"""Check replicated Sionna RT coverage inputs before reducing disjoint TX shards."""

from collections.abc import Mapping
from contextlib import contextmanager
from hashlib import blake2b

import torch
import torch.distributed as dist


_FIELDS = ("engine", "grid", "geometry", "transmitters", "arrays", "beams", "propagation", "positions", "powers")
_BYTES = 16


def _update(digest, value):
    # Include shape, dtype and framing. Device indices are local to each rank.
    if isinstance(value, torch.Tensor):
        digest.update(repr((tuple(value.shape), value.dtype)).encode())
        data = value.detach().resolve_conj().resolve_neg().contiguous().view(-1)
        # A zero- or one-element view can be contiguous with a non-unit stride.
        if data.stride(0) != 1:
            data = data.clone(memory_format=torch.contiguous_format)
        for chunk in data.split(1 << 20):
            digest.update(memoryview(chunk.view(torch.uint8).cpu().numpy()))
    elif isinstance(value, Mapping):
        digest.update(b"{")
        for key in sorted(value):
            _update(digest, key)
            _update(digest, value[key])
        digest.update(b"}")
    elif isinstance(value, (tuple, list)):
        digest.update(b"[")
        for item in value:
            _update(digest, item)
        digest.update(b"]")
    else:
        digest.update(repr(value).encode())
    digest.update(b"\x00")


def _digest(value):
    digest = blake2b(digest_size=_BYTES)
    _update(digest, value)
    return digest.digest()


def _array(array):
    if array is None:
        return None
    pattern = array.antenna_pattern
    vertical = getattr(pattern, "v_pattern", None)
    return (array.normalized_positions, type(pattern).__qualname__, getattr(pattern, "polarization", None),
            getattr(pattern, "polarization_model", None), getattr(vertical, "__qualname__", None))


def _material(mat):
    if mat is None:
        return None
    # Fitted material tensors can be stored outside the module's state_dict.
    values = {key: value for key, value in vars(mat).items() if isinstance(value, torch.Tensor)}
    pattern = getattr(mat, "scattering_pattern", None)
    return type(mat).__qualname__, type(pattern).__qualname__, mat.state_dict(), values


def scene_fields(scene, grid, arrays, beams, propagation):
    """Include global transmitter order, before any per-rank partition."""
    # Equivalent arrays can be shared by identity on only a subset of ranks.
    unique = {a: _digest(_array(a)) for a in dict.fromkeys(arrays)}
    layout = [unique[a] for a in arrays]
    orientations = torch.stack([tx.orientation for tx in scene.transmitters.values()])
    geometry = {k: v for k, v in scene.bvh.items() if isinstance(v, torch.Tensor)}
    materials = {}
    if propagation.max_depth:
        by_object = scene.material_per_object
        frozen = {id(m): m for m in by_object.values()}
        values = {key: _digest(_material(m)) for key, m in frozen.items()}
        materials = {i: values[id(m)] for i, m in by_object.items()}
    return dict(grid=(grid.center, grid.orientation, grid.size, grid.cell_size, grid.cells_per_dim),
                geometry=geometry, transmitters=(grid.tx_names, grid.tx_positions, grid.tx_powers, orientations),
                arrays=(_array(scene.rx_array), layout), beams=beams,
                propagation=(propagation, scene.frequency, scene.bandwidth, scene.temperature, materials))


@torch.inference_mode(False)
def _exchange(device, stage, failed, signature):
    # Even a bad local request must join the same fixed-size collective.
    packet = bytes([stage, failed]) + signature
    local = torch.tensor(list(packet), dtype=torch.uint8, device=device)
    peers = [torch.empty_like(local) for _ in range(dist.get_world_size())]
    dist.all_gather(peers, local)
    rows = torch.stack(peers).cpu().tolist()
    invalid = [i for i, row in enumerate(rows) if row[1]]
    if invalid:
        raise ValueError(f"Distributed coverage input validation failed on ranks {invalid}")
    if any(row[0] != stage for row in rows):
        raise ValueError("Distributed coverage operation mismatch across ranks")
    for index, name in enumerate(_FIELDS):
        start = 2 + index * _BYTES
        field = slice(start, start + _BYTES)
        if any(row[field] != rows[0][field] for row in rows[1:]):
            raise ValueError(f"Distributed coverage {name} mismatch across ranks")


@contextmanager
def rank_check(device, operation):
    """Use one exchange for setup or an entire input block, including empty blocks."""
    if not dist.is_available() or not dist.is_initialized():
        raise RuntimeError("Distributed coverage requires an initialized process group")
    stage = ("prepare", "solve", "simulate").index(operation)
    fields = {}
    try:
        yield fields
        signature = b"".join(_digest(fields[k]) if k in fields else bytes(_BYTES) for k in _FIELDS)
    except Exception:
        _exchange(device, stage, True, bytes(len(_FIELDS) * _BYTES))
        raise
    _exchange(device, stage, False, signature)
    fields["signature"] = signature
