#
# SPDX-FileCopyrightText: Copyright (c) 2021-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""Deterministic direction-keyed random draws for 3GPP TR 38.901, clause 7.9.2.

Ported from ``sionna/rt/rcs/tr38901/random_draws.py`` (Sionna RT 2.2.1).
Uses bit-exact 4-round TEA-32 hashing with zero Mitsuba or Dr.Jit dependencies.
"""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np
import torch

STREAM_SIGMA_S = 0
STREAM_XPR = 1
STREAM_PHASE_THETA_THETA = 2
STREAM_PHASE_PHI_PHI = 3
STREAM_PHASE_CROSS = 4

_KEY_SALT = np.uint32(0x9E3779B9)
_MIN_UNIFORM = 1e-7
_MAX_UNIFORM = 1.0 - 1e-7
_SQRT_2 = math.sqrt(2.0)


def _sample_tea_32(v0: np.ndarray, v1: np.ndarray, rounds: int = 4) -> np.ndarray:
    """Bit-exact 4-round TEA-32 hash returning ``v0`` as uint32."""
    with np.errstate(over="ignore"):
        v0 = np.asarray(v0, dtype=np.uint32).copy()
        v1 = np.asarray(v1, dtype=np.uint32).copy()
        s = np.uint32(0)
        delta = np.uint32(0x9E3779B9)
        k0 = np.uint32(0xA341316C)
        k1 = np.uint32(0xC8013EA4)
        k2 = np.uint32(0xAD90777D)
        k3 = np.uint32(0x7E95761E)
        for _ in range(rounds):
            s = np.uint32(s + delta)
            v0 = v0 + (((v1 << np.uint32(4)) + k0) ^ (v1 + s) ^ ((v1 >> np.uint32(5)) + k1))
            v1 = v1 + (((v0 << np.uint32(4)) + k2) ^ (v0 + s) ^ ((v0 >> np.uint32(5)) + k3))
    return v0


def _sample_tea_float32(v0: np.ndarray, v1: np.ndarray) -> np.ndarray:
    """Convert TEA-32 hash to uniform float32 in ``[0, 1)``."""
    h = _sample_tea_32(v0, v1)
    bits = (h >> np.uint32(9)) | np.uint32(0x3F800000)
    return bits.view(np.float32) - np.float32(1.0)


def _hash_direction(k: torch.Tensor, seed: int) -> np.ndarray:
    k_np = np.ascontiguousarray(k.detach().cpu().to(torch.float32).numpy())
    shape = k_np.shape[:-1]
    h = np.full(shape, np.uint32(seed & 0xFFFFFFFF), dtype=np.uint32)
    for axis in range(3):
        comp_bits = np.ascontiguousarray(k_np[..., axis]).view(np.uint32)
        h = _sample_tea_32(h, comp_bits)
    return h


def direction_keys(
    k_i: torch.Tensor,
    k_s: torch.Tensor,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Hash a pair of directions into symmetric, ordered, and reversed uint32 keys."""
    hash_i = _hash_direction(k_i, seed)
    hash_s = _hash_direction(k_s, seed)
    with np.errstate(over="ignore"):
        sym = _sample_tea_32(hash_i + hash_s, np.full_like(hash_i, _KEY_SALT))
    return sym, _sample_tea_32(hash_i, hash_s), _sample_tea_32(hash_s, hash_i)


def uniform(
    key: np.ndarray,
    stream: int,
    *,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Draw uniform samples in ``[0, 1)`` for ``(key, stream)``."""
    u_np = _sample_tea_float32(key, np.full_like(key, np.uint32(stream)))
    return torch.from_numpy(u_np).to(dtype=dtype, device=device)


def gaussian(
    key: np.ndarray,
    stream: int,
    mean: float,
    std: float,
    *,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Draw Gaussian samples via inverse normal CDF."""
    u = uniform(key, stream, dtype=dtype, device=device).clamp(_MIN_UNIFORM, _MAX_UNIFORM)
    return mean + (std * _SQRT_2) * torch.erfinv(2.0 * u - 1.0)


def phase(
    key: np.ndarray,
    stream: int,
    *,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Draw uniform phases in ``(-pi, pi)`` [rad]."""
    u = uniform(key, stream, dtype=dtype, device=device)
    return (2.0 * math.pi) * u - math.pi
