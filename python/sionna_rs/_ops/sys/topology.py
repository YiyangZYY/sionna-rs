"""Hexagonal-grid wraparound distance as a PyTorch custom operation:
`sionna_rs::hex_wraparound`.

Registered with `torch.library.custom_op`, so it works with `torch.compile`
and CUDA graphs. PyTorch allocates every output; the engine
(`_native.sys.topology`) writes into it on PyTorch's current stream.
"""

import torch
from torch import Tensor

from sionna_rs import _native
from sionna_rs._ops.launch import aligned, padded, raw


def _native_mod():
    return _native.sys.topology


@torch.library.custom_op("sionna_rs::hex_wraparound", mutates_args=())
def _hex_wraparound(
    ut_xy: Tensor,
    bs_xy: Tensor,
    mirror_offsets: Tensor,
) -> tuple[Tensor, Tensor]:
    num_ut = ut_xy.shape[0]
    num_bs = bs_xy.shape[0]
    if num_ut == 0:
        return (
            ut_xy.new_empty(0, num_bs),
            ut_xy.new_empty(0, num_bs, 2),
        )

    ut = padded(aligned(ut_xy), fill=0.0)
    bs = aligned(bs_xy)
    offsets = aligned(mirror_offsets)

    m = ut.shape[0]
    out_dist = torch.empty(m, num_bs, dtype=ut.dtype, device=ut.device)
    out_pos = torch.empty(m, num_bs, 2, dtype=ut.dtype, device=ut.device)
    _native_mod().hex_wraparound(
        out_dist.data_ptr(),
        out_pos.data_ptr(),
        ut.data_ptr(),
        bs.data_ptr(),
        offsets.data_ptr(),
        m,
        num_bs,
        *raw(ut),
    )
    return out_dist[:num_ut], out_pos[:num_ut]


@_hex_wraparound.register_fake
def _(ut_xy, bs_xy, mirror_offsets):
    num_ut = ut_xy.shape[0]
    num_bs = bs_xy.shape[0]
    return (
        ut_xy.new_empty(num_ut, num_bs),
        ut_xy.new_empty(num_ut, num_bs, 2),
    )


def runs(ut_xy: Tensor, bs_xy: Tensor, mirror_offsets: Tensor) -> bool:
    """Whether the engine runs `hex_wraparound` for these tensors."""
    if not hasattr(_native, "sys") or not hasattr(_native.sys, "topology"):
        return False
    if ut_xy.device != bs_xy.device or ut_xy.device != mirror_offsets.device:
        return False
    if ut_xy.dtype != bs_xy.dtype or ut_xy.dtype != mirror_offsets.dtype:
        return False
    if ut_xy.ndim < 2 or ut_xy.shape[-1] != 2:
        return False
    if bs_xy.ndim != 2 or bs_xy.shape[-1] != 2 or bs_xy.shape[0] == 0:
        return False
    if mirror_offsets.shape != (7, 2):
        return False
    if ut_xy.device.type == "cpu":
        return ut_xy.dtype in (torch.float32, torch.float64)
    return (
        ut_xy.device.type == "cuda"
        and _native.HAS_CUDA
        and ut_xy.dtype == torch.float32
    )


def hex_wraparound(
    ut_xy: Tensor,
    bs_xy: Tensor,
    mirror_offsets: Tensor,
) -> tuple[Tensor, Tensor]:
    """Compute `(min_dist, closest_pos)` for `ut_xy` `[..., 2]`, `bs_xy`
    `[num_bs, 2]`, and `mirror_offsets` `[7, 2]`.

    Returns `min_dist` `[..., num_bs]` and `closest_pos` `[..., num_bs, 2]`.
    """
    if ut_xy.ndim < 2 or ut_xy.shape[-1] != 2:
        raise ValueError(f"ut_xy must have shape [..., 2], got {list(ut_xy.shape)}")
    if bs_xy.ndim != 2 or bs_xy.shape[-1] != 2:
        raise ValueError(f"bs_xy must have shape [num_bs, 2], got {list(bs_xy.shape)}")
    if mirror_offsets.shape != (7, 2):
        raise ValueError(
            f"mirror_offsets must have shape [7, 2], got {list(mirror_offsets.shape)}"
        )

    batch_shape = ut_xy.shape[:-1]
    num_ut = ut_xy.numel() // 2
    num_bs = bs_xy.shape[0]
    dist, pos = _hex_wraparound(ut_xy.reshape(num_ut, 2), bs_xy, mirror_offsets)
    return dist.reshape(*batch_shape, num_bs), pos.reshape(*batch_shape, num_bs, 2)
