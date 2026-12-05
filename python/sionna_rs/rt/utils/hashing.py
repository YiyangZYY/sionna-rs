#
# SPDX-FileCopyrightText: Copyright (c) 2021-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""Hashing utilities for path solvers.

Ported from ``sionna/rt/utils/hashing.py`` (Sionna RT 2.2.1).
"""

from __future__ import annotations

from typing import Literal, Tuple

import torch

from .geometry import dot, normalize
from .misc import _as_float_tensor

# 64-bit FNV-1a offset basis (14695981039346656037) in signed int64 two's complement
_FNV1A_OFFSET_BASIS_I64 = 14695981039346656037 - (1 << 64)
_FNV1A_PRIME_I64 = 1099511628211
_LOGICAL_SHR8_MASK = 0x00FFFFFFFFFFFFFF


def hash_fnv1a(
    x: torch.Tensor,
    h: torch.Tensor | int = _FNV1A_OFFSET_BASIS_I64,
    num_bytes: int | None = None,
) -> torch.Tensor:
    """64-bit FNV-1a hash function for integer tensors (int32/uint32 or int64).

    Returns ``torch.int64`` whose bit pattern matches unsigned 64-bit FNV-1a.
    """
    if num_bytes is None:
        if x.dtype in (torch.int32, torch.uint32):
            num_bytes = 4
        elif x.dtype == torch.int64:
            num_bytes = 8
        else:
            raise TypeError(f"Unsupported dtype for hash_fnv1a: {x.dtype}")

    if x.dtype == torch.int32:
        x_u64 = x.to(torch.int64) & 0xFFFFFFFF
    else:
        x_u64 = x.to(torch.int64)

    if isinstance(h, int):
        h_val = h - (1 << 64) if h >= (1 << 63) else h
        h_t = torch.full_like(x_u64, h_val, dtype=torch.int64)
    else:
        h_t = h.to(dtype=torch.int64, device=x_u64.device)

    for _ in range(num_bytes):
        h_t = (h_t ^ (x_u64 & 0xFF)) * _FNV1A_PRIME_I64
        x_u64 = (x_u64 >> 8) & _LOGICAL_SHR8_MASK

    return h_t


def hash_path(
    primitives: torch.Tensor,
    objects: torch.Tensor | None = None,
    interactions: torch.Tensor | None = None,
) -> torch.Tensor:
    """Deterministic 64-bit FNV-1a hash for batched path sequences.

    :param primitives: Integer tensor of shape ``(..., depth)`` of primitive IDs.
    :param objects: Optional integer tensor of shape ``(..., depth)`` of object IDs.
    :param interactions: Optional integer tensor of shape ``(..., depth)`` of interaction types.
    :return: ``torch.int64`` tensor of shape ``(...)`` containing per-path hashes.
    """
    if primitives.ndim == 1:
        primitives = primitives.unsqueeze(0)
        squeeze = True
    else:
        squeeze = False

    depth = primitives.shape[-1]
    h = torch.full(
        primitives.shape[:-1],
        _FNV1A_OFFSET_BASIS_I64,
        dtype=torch.int64,
        device=primitives.device,
    )
    for d in range(depth):
        h = hash_fnv1a(primitives[..., d].to(torch.int32), h=h, num_bytes=4)
        if objects is not None:
            obj_d = objects[..., d] if not squeeze else objects[d]
            h = hash_fnv1a(obj_d.to(torch.int32), h=h, num_bytes=4)
        if interactions is not None:
            int_d = interactions[..., d] if not squeeze else interactions[d]
            h = hash_fnv1a(int_d.to(torch.int32), h=h, num_bytes=4)

    return h.squeeze(0) if squeeze else h


class GeometricElementHasher:
    """Base class for hashing geometric elements with quantization."""

    def __init__(self, op: Literal["round", "floor"] = "round"):
        if op not in ("round", "floor"):
            raise ValueError("`op` must be 'round' or 'floor'")
        self.op = getattr(torch, op)
        self.offset = 0.04281 if op == "round" else 0.06284

    def quantize(self, x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
        """Quantize float32 tensor and reinterpret bits as int32 (matching Sionna's uint32 bit pattern)."""
        x = _as_float_tensor(x, dtype=torch.float32)
        x = torch.where(torch.abs(x) < eps, torch.zeros_like(x), x)
        x = self.op((x + self.offset * eps) / eps).contiguous()
        return x.view(torch.int32)

    def __call__(self, *args, **kwargs):
        raise NotImplementedError("This is an abstract class.")


class PlaneHasher(GeometricElementHasher):
    """Hash function for planes defined by normal ``n`` and point ``p``."""

    def __call__(self, n: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        n = normalize(_as_float_tensor(n, dtype=torch.float32))
        p = _as_float_tensor(p, dtype=torch.float32, device=n.device)

        flip_eps = 1e-4
        nx, ny, nz = n[..., 0], n[..., 1], n[..., 2]
        flip_n = (
            (nz < -flip_eps)
            | ((torch.abs(nz) < flip_eps) & (ny < -flip_eps))
            | ((torch.abs(nz) < flip_eps) & (torch.abs(ny) < flip_eps) & (nx < -flip_eps))
        )
        n = torch.where(flip_n.unsqueeze(-1), -n, n)
        d = dot(n, p)

        h = hash_fnv1a(self.quantize(n[..., 0]), num_bytes=4)
        h = hash_fnv1a(self.quantize(n[..., 1]), h=h, num_bytes=4)
        h = hash_fnv1a(self.quantize(n[..., 2]), h=h, num_bytes=4)
        h = hash_fnv1a(self.quantize(d, eps=1e-3), h=h, num_bytes=4)
        return h


class EdgeHasher(GeometricElementHasher):
    """Hash function for undirected 3D edges ``(p1, p2)``."""

    def should_swap(
        self,
        p1: torch.Tensor,
        p2: torch.Tensor,
        apply_quantization: bool = True,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, ...], Tuple[torch.Tensor, ...]]:
        """Returns mask indicating whether endpoints should be swapped for canonical ordering."""
        p1 = _as_float_tensor(p1, dtype=torch.float32)
        p2 = _as_float_tensor(p2, dtype=torch.float32, device=p1.device)
        if apply_quantization:
            q1 = (
                self.quantize(p1[..., 0]),
                self.quantize(p1[..., 1]),
                self.quantize(p1[..., 2]),
            )
            q2 = (
                self.quantize(p2[..., 0]),
                self.quantize(p2[..., 1]),
                self.quantize(p2[..., 2]),
            )
            # Unsigned 32-bit comparison using int64
            u1 = tuple(c.to(torch.int64) & 0xFFFFFFFF for c in q1)
            u2 = tuple(c.to(torch.int64) & 0xFFFFFFFF for c in q2)
            flip = (
                (u2[2] < u1[2])
                | ((u2[2] == u1[2]) & (u2[1] < u1[1]))
                | ((u2[2] == u1[2]) & (u2[1] == u1[1]) & (u2[0] < u1[0]))
            )
            return flip, q1, q2

        q1 = (p1[..., 0], p1[..., 1], p1[..., 2])
        q2 = (p2[..., 0], p2[..., 1], p2[..., 2])
        flip = (
            (q2[2] < q1[2])
            | ((q2[2] == q1[2]) & (q2[1] < q1[1]))
            | ((q2[2] == q1[2]) & (q2[1] == q1[1]) & (q2[0] < q1[0]))
        )
        return flip, q1, q2

    def __call__(self, p1: torch.Tensor, p2: torch.Tensor) -> torch.Tensor:
        flip_points, q1, q2 = self.should_swap(p1, p2)
        a = tuple(torch.where(flip_points, c2, c1) for c1, c2 in zip(q1, q2))
        b = tuple(torch.where(flip_points, c1, c2) for c1, c2 in zip(q1, q2))

        h = hash_fnv1a(a[0], num_bytes=4)
        h = hash_fnv1a(a[1], h=h, num_bytes=4)
        h = hash_fnv1a(a[2], h=h, num_bytes=4)
        h = hash_fnv1a(b[0], h=h, num_bytes=4)
        h = hash_fnv1a(b[1], h=h, num_bytes=4)
        h = hash_fnv1a(b[2], h=h, num_bytes=4)
        return h
