"""What every custom operation does to its tensors before the engine sees them.

Called inside the custom ops, where `torch.compile` does not trace (it cannot
follow `data_ptr()`).
"""

import torch
from torch import Tensor

from sionna_rs import _native

# Rows per CUDA kernel block: on a GPU, row counts are padded to a multiple.
CUDA_BLOCK = getattr(_native, "CUDA_BLOCK", 1)


def aligned(t: Tensor) -> Tensor:
    """`t`, contiguous and starting on a 16-byte boundary, copied if need be.

    cutile specialises each kernel on how its pointers align, and that is part
    of the kernel's cache key. Fixing the alignment keeps every launch on a
    kernel the wheel ships; a slice such as `y[1:]` would otherwise need a new
    one compiled at first use.
    """
    t = t.contiguous()
    return t if t.data_ptr() % 16 == 0 else t.clone()


def block_rows(t: Tensor) -> int:
    """The row count `t`'s device works in blocks of: `CUDA_BLOCK` on a GPU, 1
    (no padding) on CPU."""
    return CUDA_BLOCK if t.device.type == "cuda" else 1


def padded(t: Tensor, fill: float = 0.0) -> Tensor:
    """`t` with rows appended up to a multiple of `block_rows(t)`.

    The kernels work in blocks of rows; the padding rows are computed and
    dropped. `fill` must be harmless there (1.0 for a noise variance).
    """
    extra = -t.shape[0] % block_rows(t)
    if extra == 0:
        return t
    return torch.cat([t, t.new_full((extra, *t.shape[1:]), fill)])


def raw(t: Tensor) -> tuple[str, str, int, int]:
    """The dtype and device facts the engine takes after the pointers:
    `(dtype, device type, device index, stream handle)`."""
    dtype = str(t.dtype).removeprefix("torch.")
    if t.device.type == "cuda":
        stream = torch.cuda.current_stream(t.device).cuda_stream
        return dtype, "cuda", t.device.index, stream
    return dtype, t.device.type, 0, 0
