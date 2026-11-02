"""Shape and indexing helpers.

Follows `sionna/phy/utils/tensors.py` in Sionna 2.2.1 (kind a, plain PyTorch).
`random_tensor_from_values` takes a `generator` instead of reading Sionna's
global RNG, and `enumerate_indices` a `device` instead of its global device.
"""

import torch
from torch import Tensor

__all__ = ["expand_to_rank", "flatten_dims", "flatten_last_dims", "insert_dims", "split_dim",
           "diag_part_axis", "flatten_multi_index", "gather_from_batched_indices",
           "tensor_values_are_in_set", "random_tensor_from_values", "enumerate_indices",
           "find_true_position"]


def insert_dims(tensor: Tensor, num_dims: int, axis: int = -1) -> Tensor:
    """Insert `num_dims` axes of size one at `axis`, in `[-(rank + 1), rank]`."""
    if num_dims < 0:
        raise ValueError("`num_dims` must be nonnegative")
    rank = tensor.dim()
    if not -(rank + 1) <= axis <= rank:
        raise ValueError("`axis` must be in the range [-(D+1), D]")
    axis = axis if axis >= 0 else rank + axis + 1
    shape = list(tensor.shape)
    return tensor.reshape(shape[:axis] + [1] * num_dims + shape[axis:])


def expand_to_rank(tensor: Tensor, target_rank: int, axis: int = -1) -> Tensor:
    """Insert axes of size one at `axis` until `tensor` has `target_rank` axes."""
    return insert_dims(tensor, max(target_rank - tensor.dim(), 0), axis)


def flatten_dims(tensor: Tensor, num_dims: int, axis: int) -> Tensor:
    """Merge the `num_dims` axes starting at `axis` into one."""
    if num_dims < 2:
        raise ValueError("`num_dims` must be >= 2")
    if num_dims > tensor.dim():
        raise ValueError("`num_dims` must be <= rank(`tensor`)")
    if not 0 <= axis <= tensor.dim() - 1:
        raise ValueError("`axis` must satisfy 0 <= `axis` <= rank(`tensor`) - 1")
    if num_dims + axis > tensor.dim():
        raise ValueError("`num_dims` + `axis` must be <= rank(`tensor`)")
    return torch.flatten(tensor, start_dim=axis, end_dim=axis + num_dims - 1)


def flatten_last_dims(tensor: Tensor, num_dims: int = 2) -> Tensor:
    """Merge the last `num_dims` axes into one."""
    if num_dims < 2:
        raise ValueError("`num_dims` must be >= 2")
    if num_dims > tensor.dim():
        raise ValueError("`num_dims` must be <= rank(`tensor`)")
    return torch.flatten(tensor, start_dim=-num_dims)


def split_dim(tensor: Tensor, shape, axis: int) -> Tensor:
    """Split axis `axis` into axes of the given `shape`."""
    if not 0 <= axis <= tensor.dim() - 1:
        raise ValueError("`axis` must satisfy 0 <= `axis` <= rank(`tensor`) - 1")
    s = list(tensor.shape)
    return tensor.reshape(s[:axis] + list(shape) + s[axis + 1:])


def diag_part_axis(tensor: Tensor, axis: int, offset: int = 0) -> Tensor:
    """The diagonal of axes `axis` and `axis + 1`, left in place of `axis`."""
    if tensor.dim() < 2:
        raise ValueError("The input tensor must have rank >= 2")
    rank = tensor.dim()
    axis = axis + rank if axis < 0 else axis
    if not 0 <= axis <= rank - 2:
        raise ValueError("`axis` must satisfy 0 <= `axis` <= rank(`tensor`) - 2")
    return torch.diagonal(tensor, offset=offset, dim1=axis, dim2=axis + 1).movedim(-1, axis)


def flatten_multi_index(indices: Tensor, shape) -> Tensor:
    """Row-major flat index of each multi-index `[..., len(shape)]`."""
    indices = indices.to(torch.int64)
    shape = torch.tensor(list(shape), dtype=torch.int64, device=indices.device)
    if not bool((indices >= 0).all()):
        raise ValueError("`indices` must be non-negative")
    if not bool((indices < shape).all()):
        raise ValueError("`indices` are out of bounds for `shape`")
    strides = torch.cat([shape[1:], shape.new_ones(1)]).flip(0).cumprod(0).flip(0)
    return (indices * strides).sum(dim=-1)


def gather_from_batched_indices(params: Tensor, indices: Tensor) -> Tensor:
    """`params[i_0, ..., i_n]` for each full multi-index in `indices[..., rank]`."""
    return params.reshape(-1)[flatten_multi_index(indices, params.shape)]


def tensor_values_are_in_set(tensor: Tensor, admissible_set) -> Tensor:
    """Whether every element of `tensor` is in `admissible_set`."""
    admissible_set = torch.as_tensor(admissible_set, device=tensor.device)
    return torch.all(torch.isin(tensor, admissible_set))


def random_tensor_from_values(values, shape, dtype: torch.dtype | None = None,
                              generator: torch.Generator | None = None) -> Tensor:
    """A tensor of `shape` whose elements are drawn uniformly from `values`."""
    values = torch.as_tensor(values)
    indices = torch.randint(0, len(values), tuple(shape), device=values.device,
                            generator=generator)
    tensor = values[indices]
    return tensor if dtype is None else tensor.to(dtype)


def enumerate_indices(bounds, device: torch.device | str | None = None) -> Tensor:
    """Every multi-index below `bounds`, in row-major order, `[prod(bounds), len(bounds)]`."""
    if isinstance(bounds, Tensor):
        device = bounds.device if device is None else device
        bounds = bounds.tolist()
    return torch.cartesian_prod(*[torch.arange(b, device=device) for b in bounds])


def find_true_position(bool_tensor: Tensor, side: str = "last", axis: int = -1) -> Tensor:
    """Index of the first or last `True` along `axis`, or -1 where there is none."""
    if side not in ("first", "last"):
        raise ValueError("side must be 'first' or 'last'")
    as_int = bool_tensor.to(torch.int32)
    if side == "first":
        index = torch.argmax(as_int, dim=axis)
    else:
        index = bool_tensor.shape[axis] - 1 - torch.argmax(as_int.flip(axis), dim=axis)
    return torch.where(bool_tensor.any(dim=axis), index, torch.full_like(index, -1))
