"""Fused QAM map -> per-symbol fading `h` + Philox AWGN -> coherent demap as a
PyTorch custom operation, `sionna_rs::coded_ofdm_fading_demap`.

Registered with `torch.library.custom_op` so it works with `torch.compile` and
CUDA-graph capture.
"""

import torch
from torch import Tensor

from sionna_rs import _native
from sionna_rs._ops import launch
from sionna_rs._ops.launch import aligned, padded, raw

_coded_ofdm = _native.links.coded_ofdm
GPU_BITS = (2, 4, 6, 8)


def _rng_words(seed: int, offset: int, device: torch.device) -> Tensor:
    s = int(seed) & 0xFFFF_FFFF_FFFF_FFFF
    o = int(offset) & 0xFFFF_FFFF_FFFF_FFFF
    out = torch.empty(4, dtype=torch.int64, device=device)
    out[0].fill_(s & 0xFFFF_FFFF)
    out[1].fill_((s >> 32) & 0xFFFF_FFFF)
    out[2].fill_(o & 0xFFFF_FFFF)
    out[3].fill_((o >> 32) & 0xFFFF_FFFF)
    return out.to(torch.uint32)


@torch.library.custom_op("sionna_rs::coded_ofdm_fading_demap", mutates_args=())
def _map_fading_awgn_demap(bits: Tensor, points: Tensor, h: Tensor, no: float,
                           seed: int, offset: int, method: str) -> Tensor:
    num_symbols, num_bits = bits.shape
    if num_symbols == 0:
        return points.new_empty(0, num_bits)
    rows = launch.block_rows(bits)
    bits_p = padded(aligned(bits.to(torch.uint8)))
    h_p = padded(aligned(h))
    pts = aligned(points)
    padded_syms = bits_p.shape[0]
    llr = pts.new_empty(padded_syms, num_bits)
    if rows > 1:
        rng = aligned(_rng_words(seed, offset, bits.device))
        rng_ptr = rng.data_ptr()
    else:
        rng_ptr = 0
    _coded_ofdm.map_fading_awgn_demap(
        llr.data_ptr(), bits_p.data_ptr(), pts.data_ptr(), h_p.data_ptr(), rng_ptr,
        padded_syms, num_bits, float(no), int(seed) & 0xFFFF_FFFF_FFFF_FFFF,
        int(offset) & 0xFFFF_FFFF_FFFF_FFFF, method, *raw(llr),
    )
    return llr[:num_symbols]


@_map_fading_awgn_demap.register_fake
def _(bits, points, h, no, seed, offset, method):
    return points.new_empty(bits.shape[0], bits.shape[1])


def map_fading_awgn_demap(bits: Tensor, points: Tensor, h: Tensor, no: float,
                          seed: int = 0, offset: int = 0, method: str = "app") -> Tensor:
    """Maps `[..., num_bits]` binary bits through QAM `points` (`[2^K, 2]`),
    multiplies by complex channel `h` (`[..., 2]` real pairs or complex), adds
    Philox AWGN of variance `no`, and returns `[..., num_bits]` coherent logits."""
    if bits.device != points.device or bits.device != h.device:
        raise ValueError("bits, points and h must be on the same device.")
    if points.dim() != 2 or points.shape[1] != 2:
        raise ValueError("points must have shape [2^num_bits, 2]")
    num_bits = bits.shape[-1]
    if points.shape[0] != (1 << num_bits):
        raise ValueError(f"expected {1 << num_bits} constellation points, got {points.shape[0]}")
    h_real = torch.view_as_real(h) if h.is_complex() else h
    bits_2d = bits.reshape(-1, num_bits)
    h_2d = h_real.reshape(-1, 2).to(dtype=points.dtype)
    if h_2d.shape[0] != bits_2d.shape[0]:
        raise ValueError(f"h has {h_2d.shape[0]} symbols, expected {bits_2d.shape[0]}")
    out = _map_fading_awgn_demap(bits_2d, points, h_2d, float(no), int(seed), int(offset), method)
    return out.reshape(bits.shape)
