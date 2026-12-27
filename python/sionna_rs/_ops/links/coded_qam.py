"""Fused QAM map -> Philox channel (AWGN or Rayleigh fading) -> demap as a
PyTorch custom operation, `sionna_rs::coded_qam_channel`.

Registered with `torch.library.custom_op` so it works with `torch.compile` and
CUDA-graph capture. On GPU, symbol counts are padded to a multiple of
`CUDA_BLOCK`, and `(seed, offset)` is passed in a 4-word `uint32` buffer so
every seed hits the same cached cubin.
"""

import torch
from torch import Tensor

from sionna_rs import _native
from sionna_rs._ops import launch
from sionna_rs._ops.launch import aligned, padded, raw

_coded_qam = _native.links.coded_qam
GPU_BITS = (2, 4, 6, 8)
CHANNELS = ("awgn", "rayleigh")


def _rng_words(seed: int, offset: int, device: torch.device) -> Tensor:
    s = int(seed) & 0xFFFF_FFFF_FFFF_FFFF
    o = int(offset) & 0xFFFF_FFFF_FFFF_FFFF
    # Built on-device with scalar fills so CUDA-graph capture does not trigger
    # a pageable host-to-device copy.
    out = torch.empty(4, dtype=torch.int64, device=device)
    out[0].fill_(s & 0xFFFF_FFFF)
    out[1].fill_((s >> 32) & 0xFFFF_FFFF)
    out[2].fill_(o & 0xFFFF_FFFF)
    out[3].fill_((o >> 32) & 0xFFFF_FFFF)
    return out.to(torch.uint32)


@torch.library.custom_op("sionna_rs::coded_qam_channel", mutates_args=())
def _map_channel_demap(bits: Tensor, points: Tensor, no: float, seed: int, offset: int,
                       method: str, channel: str) -> Tensor:
    num_symbols, num_bits = bits.shape
    if num_symbols == 0:
        return points.new_empty(0, num_bits)
    rows = launch.block_rows(bits)
    bits_p = padded(aligned(bits.to(torch.uint8)))
    pts = aligned(points)
    padded_syms = bits_p.shape[0]
    llr = pts.new_empty(padded_syms, num_bits)
    if rows > 1:
        rng = aligned(_rng_words(seed, offset, bits.device))
        rng_ptr = rng.data_ptr()
    else:
        rng_ptr = 0
    _coded_qam.map_channel_demap(
        llr.data_ptr(), bits_p.data_ptr(), pts.data_ptr(), rng_ptr,
        padded_syms, num_bits, float(no), int(seed) & 0xFFFF_FFFF_FFFF_FFFF,
        int(offset) & 0xFFFF_FFFF_FFFF_FFFF, method, channel, *raw(llr),
    )
    return llr[:num_symbols]


@_map_channel_demap.register_fake
def _(bits, points, no, seed, offset, method, channel):
    return points.new_empty(bits.shape[0], bits.shape[1])


def runs(points: Tensor, num_bits: int) -> bool:
    """Whether the fused engine supports these inputs."""
    if points.device.type == "cpu":
        return points.dtype in (torch.float32, torch.float64) and 1 <= num_bits <= 16
    return (points.device.type == "cuda" and _native.HAS_CUDA
            and points.dtype == torch.float32 and num_bits in GPU_BITS)


def map_channel_demap(bits: Tensor, points: Tensor, no: float, seed: int = 0,
                      offset: int = 0, method: str = "app", channel: str = "awgn") -> Tensor:
    """Maps `[..., num_bits]` binary bits through QAM `points` (`[2^K, 2]` real
    pairs), passes them through `channel` with Philox AWGN of variance `no`, and
    returns `[..., num_bits]` demapped logits.

    `channel` is "awgn" (`y = x + n`) or "rayleigh" (`y = h x + n`, an i.i.d.
    `CN(0, 1)` gain `h` per symbol that the demapper knows). Symbol `s` draws
    its noise and gain from Philox at counter `offset + s`."""
    if channel not in CHANNELS:
        raise ValueError(f"channel must be one of {CHANNELS}, got {channel!r}")
    if bits.device != points.device:
        raise ValueError("bits and points must be on the same device.")
    if points.dim() != 2 or points.shape[1] != 2:
        raise ValueError("points must have shape [2^num_bits, 2]")
    num_bits = bits.shape[-1]
    if points.shape[0] != (1 << num_bits):
        raise ValueError(f"expected {1 << num_bits} constellation points, got {points.shape[0]}")
    out = _map_channel_demap(bits.reshape(-1, num_bits), points, float(no), int(seed),
                             int(offset), method, channel)
    return out.reshape(bits.shape)
