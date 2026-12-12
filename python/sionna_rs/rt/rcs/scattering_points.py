#
# SPDX-FileCopyrightText: Copyright (c) 2021-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""Collection of scattering points of a sensing target.

Ported from ``sionna/rt/rcs/scattering_points.py`` (Sionna RT 2.2.1).
Pure PyTorch implementation with zero Mitsuba or Dr.Jit dependencies.
"""

from __future__ import annotations

from dataclasses import InitVar, dataclass, field
from typing import Any, Callable, List, Tuple

import torch

from sionna_rs.rt.utils.geometry import rotation_matrix
from sionna_rs.rt.utils.jones import to_world_jones_rotator

from .cpm import CPMCallable, _resolve_cpm
from .rcs import RCSCallable, _resolve_rcs


def _as_points_3d(pts: Any, *, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Convert point-like input to a ``[N, 3]`` float tensor."""
    if pts is None:
        return torch.zeros((0, 3), dtype=dtype)
    if isinstance(pts, torch.Tensor):
        t = pts.to(dtype=dtype)
    else:
        t = torch.as_tensor(pts, dtype=dtype)
    if t.numel() == 0:
        return torch.zeros((0, 3), dtype=dtype, device=t.device)
    if t.ndim == 1:
        if t.shape[0] != 3:
            raise ValueError(f"Expected 3D point, got shape {tuple(t.shape)}")
        t = t.unsqueeze(0)
    elif t.ndim != 2 or t.shape[1] != 3:
        raise ValueError(f"Expected [N, 3] points, got shape {tuple(t.shape)}")
    return t


@dataclass
class ScatteringPoints:
    r"""Collection of scattering points of a sensing target in its LCS.

    Positions and orientations are stored as ``[N, 3]`` PyTorch tensors in the
    local coordinate system (LCS) of the sensing target.
    """

    lcs_positions: Any = None
    lcs_orientations: Any = None
    rcs: InitVar[list[str | RCSCallable] | str | RCSCallable | None] = None
    cpm: InitVar[list[str | CPMCallable] | str | CPMCallable | None] = None

    rcs_callables: List[RCSCallable] = field(default_factory=list, init=False)
    cpm_callables: List[CPMCallable] = field(default_factory=list, init=False)

    def __post_init__(self, rcs, cpm) -> None:
        self.lcs_positions = _as_points_3d(self.lcs_positions)
        num_points = int(self.lcs_positions.shape[0])

        if self.lcs_orientations is None:
            self.lcs_orientations = torch.zeros_like(self.lcs_positions)
        else:
            self.lcs_orientations = _as_points_3d(
                self.lcs_orientations, dtype=self.lcs_positions.dtype
            ).to(device=self.lcs_positions.device)
            if self.lcs_orientations.shape[0] == 0 and num_points > 0:
                self.lcs_orientations = torch.zeros_like(self.lcs_positions)

        if int(self.lcs_orientations.shape[0]) != num_points:
            raise ValueError(
                "`lcs_positions` and `lcs_orientations` must have the same number of points"
            )

        self.rcs_callables = _resolve_callables(rcs, num_points, "rcs", "RCS", _resolve_rcs)
        self.cpm_callables = _resolve_callables(cpm, num_points, "cpm", "CPM", _resolve_cpm)

    def __len__(self) -> int:
        return int(self.lcs_positions.shape[0])

    def concat(self, other: ScatteringPoints | list[ScatteringPoints]) -> ScatteringPoints:
        """Return a new collection combining ``self`` with ``other``."""
        others = other if isinstance(other, list) else [other]
        for other_ in others:
            if not isinstance(other_, ScatteringPoints):
                raise ValueError(
                    "`other` must be a ScatteringPoints instance or a list of ScatteringPoints"
                )
        collections = [self] + others
        non_empty_pos = [c.lcs_positions for c in collections if len(c) > 0]
        non_empty_ort = [c.lcs_orientations for c in collections if len(c) > 0]

        concatenated = ScatteringPoints()
        if non_empty_pos:
            device = non_empty_pos[0].device
            dtype = non_empty_pos[0].dtype
            concatenated.lcs_positions = torch.cat(
                [p.to(dtype=dtype, device=device) for p in non_empty_pos], dim=0
            )
            concatenated.lcs_orientations = torch.cat(
                [o.to(dtype=dtype, device=device) for o in non_empty_ort], dim=0
            )
        concatenated.rcs_callables = [r for c in collections for r in c.rcs_callables]
        concatenated.cpm_callables = [m for c in collections for m in c.cpm_callables]
        return concatenated

    def scaled_lcs_positions(
        self,
        st_scalings: torch.Tensor,
        st_indices: torch.Tensor,
    ) -> torch.Tensor:
        """Return LCS positions scaled by each point's owning target scaling."""
        st_scale = st_scalings[st_indices.long()]
        pos = self.lcs_positions.to(dtype=st_scale.dtype, device=st_scale.device)
        return st_scale * pos

    def gcs_positions(
        self,
        st_positions: torch.Tensor,
        st_orientations: torch.Tensor,
        st_indices: torch.Tensor,
        st_scalings: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Transform scattering-point positions from LCS to GCS."""
        idx = st_indices.long()
        st_pos = st_positions[idx]
        st_ort = st_orientations[idx]
        if st_scalings is None:
            lcs_pos = self.lcs_positions.to(dtype=st_pos.dtype, device=st_pos.device)
        else:
            lcs_pos = self.scaled_lcs_positions(st_scalings, idx)
        rot = rotation_matrix(st_ort)  # [N, 3, 3]
        return st_pos + torch.matmul(rot, lcs_pos.unsqueeze(-1)).squeeze(-1)

    def remove(self, indices: int | list[int]) -> ScatteringPoints:
        """Return a new collection without the scattering points at ``indices``."""
        num_points = len(self)
        if isinstance(indices, int):
            indices = [indices]
        elif not isinstance(indices, list) or any(not isinstance(i, int) for i in indices):
            raise ValueError("`indices` must be an integer or a list of integers")
        if any((i < 0) or (i >= num_points) for i in indices):
            raise ValueError(f"`indices` must be in the range [0, {num_points})")

        to_remove = set(indices)
        keep = [i for i in range(num_points) if i not in to_remove]

        reduced = ScatteringPoints()
        if keep:
            keep_t = torch.tensor(keep, dtype=torch.long, device=self.lcs_positions.device)
            reduced.lcs_positions = self.lcs_positions[keep_t]
            reduced.lcs_orientations = self.lcs_orientations[keep_t]
        reduced.rcs_callables = [self.rcs_callables[i] for i in keep]
        reduced.cpm_callables = [self.cpm_callables[i] for i in keep]
        return reduced

    def eval_rcs(
        self,
        k_i: torch.Tensor,
        k_s: torch.Tensor,
        st_orientations: torch.Tensor,
        st_indices: torch.Tensor,
        spst_indices: torch.Tensor,
        seed: int = 0,
    ) -> torch.Tensor:
        """Evaluate RCS [m^2] of each sample's scattering point."""
        if len(self.rcs_callables) == 0:
            return torch.zeros(k_i.shape[:-1], dtype=k_i.dtype, device=k_i.device)

        _, k_i_local, k_s_local = self._local_frame(
            k_i, k_s, st_orientations, st_indices, spst_indices
        )
        return _eval_rcs_callables(
            self.rcs_callables, spst_indices, k_i_local, k_s_local, seed
        )

    def eval_cpm(
        self,
        k_i: torch.Tensor,
        k_s: torch.Tensor,
        st_orientations: torch.Tensor,
        st_indices: torch.Tensor,
        spst_indices: torch.Tensor,
        seed: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Evaluate CPM (real, imag) in GCS implicit basis for each sample."""
        if len(self.cpm_callables) == 0:
            z = torch.zeros(k_i.shape[:-1] + (2, 2), dtype=k_i.dtype, device=k_i.device)
            return z, z.clone()

        to_world, k_i_local, k_s_local = self._local_frame(
            k_i, k_s, st_orientations, st_indices, spst_indices
        )
        cpm_real, cpm_imag = _eval_cpm_callables(
            self.cpm_callables, spst_indices, k_i_local, k_s_local, seed
        )
        return _cpm_to_world_implicit(cpm_real, cpm_imag, to_world, k_i_local, k_s_local)

    def eval_jones_matrix(
        self,
        k_i: torch.Tensor,
        k_s: torch.Tensor,
        st_orientations: torch.Tensor,
        st_indices: torch.Tensor,
        spst_indices: torch.Tensor,
        seed: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        r"""Evaluate the complex 2x2 Jones matrix :math:`\mathbf{J} = \sqrt{\sigma}\mathbf{W}_{\text{GCS}}`."""
        if len(self.rcs_callables) == 0:
            z = torch.zeros(k_i.shape[:-1] + (2, 2), dtype=k_i.dtype, device=k_i.device)
            return z, z.clone()

        to_world, k_i_local, k_s_local = self._local_frame(
            k_i, k_s, st_orientations, st_indices, spst_indices
        )
        sigma = _eval_rcs_callables(
            self.rcs_callables, spst_indices, k_i_local, k_s_local, seed
        )
        cpm_real, cpm_imag = _eval_cpm_callables(
            self.cpm_callables, spst_indices, k_i_local, k_s_local, seed
        )
        cpm_real, cpm_imag = _cpm_to_world_implicit(
            cpm_real, cpm_imag, to_world, k_i_local, k_s_local
        )
        amplitude = torch.sqrt(sigma.clamp_min(0.0)).unsqueeze(-1).unsqueeze(-1)
        return amplitude * cpm_real, amplitude * cpm_imag

    def _local_frame(
        self,
        k_i: torch.Tensor,
        k_s: torch.Tensor,
        st_orientations: torch.Tensor,
        st_indices: torch.Tensor,
        spst_indices: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute local-to-world rotation and rotate ``k_i``, ``k_s`` into LCS."""
        st_idx = st_indices.long()
        sp_idx = spst_indices.long()
        st_ort = st_orientations[st_idx].to(dtype=k_i.dtype, device=k_i.device)
        spst_ort = self.lcs_orientations.to(dtype=k_i.dtype, device=k_i.device)[sp_idx]

        to_world = torch.matmul(rotation_matrix(st_ort), rotation_matrix(spst_ort))
        to_local = to_world.transpose(-1, -2)

        k_i_local = torch.matmul(to_local, k_i.unsqueeze(-1)).squeeze(-1)
        k_s_local = torch.matmul(to_local, k_s.unsqueeze(-1)).squeeze(-1)
        return to_world, k_i_local, k_s_local


def _resolve_callables(
    callables: list[str | Callable] | str | Callable | None,
    num_points: int,
    name: str,
    kind: str,
    resolve: Callable,
) -> list[Callable]:
    if callables is None:
        callables = []
    elif isinstance(callables, str) or callable(callables):
        callables = [callables] * num_points
    elif not isinstance(callables, list):
        raise ValueError(
            f"`{name}` must be a list, a callable, or a registered {kind} name"
        )
    if len(callables) != num_points:
        raise ValueError(
            f"`{name}` must provide one entry per scattering point "
            f"(expected {num_points}, got {len(callables)})"
        )
    return [resolve(c) for c in callables]


def _eval_rcs_callables(
    callables: list[RCSCallable],
    spst_indices: torch.Tensor,
    k_i: torch.Tensor,
    k_s: torch.Tensor,
    seed: int,
) -> torch.Tensor:
    if all(c is callables[0] for c in callables[1:]):
        return callables[0](k_i, k_s, seed)

    out = torch.zeros(k_i.shape[:-1], dtype=k_i.dtype, device=k_i.device)
    sp_idx = spst_indices.long()
    for idx, fn in enumerate(callables):
        mask = sp_idx == idx
        if bool(mask.any().item()):
            out[mask] = fn(k_i[mask], k_s[mask], seed)
    return out


def _eval_cpm_callables(
    callables: list[CPMCallable],
    spst_indices: torch.Tensor,
    k_i: torch.Tensor,
    k_s: torch.Tensor,
    seed: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if all(c is callables[0] for c in callables[1:]):
        return callables[0](k_i, k_s, seed)

    out_re = torch.zeros(k_i.shape[:-1] + (2, 2), dtype=k_i.dtype, device=k_i.device)
    out_im = torch.zeros_like(out_re)
    sp_idx = spst_indices.long()
    for idx, fn in enumerate(callables):
        mask = sp_idx == idx
        if bool(mask.any().item()):
            re, im = fn(k_i[mask], k_s[mask], seed)
            out_re[mask] = re
            out_im[mask] = im
    return out_re, out_im


def _cpm_to_world_implicit(
    cpm_real: torch.Tensor,
    cpm_imag: torch.Tensor,
    to_world: torch.Tensor,
    k_i_local: torch.Tensor,
    k_s_local: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    r_in_t = to_world_jones_rotator(to_world, k_i_local).transpose(-1, -2)
    r_out = to_world_jones_rotator(to_world, k_s_local)
    return (
        torch.matmul(torch.matmul(r_out, cpm_real), r_in_t),
        torch.matmul(torch.matmul(r_out, cpm_imag), r_in_t),
    )
