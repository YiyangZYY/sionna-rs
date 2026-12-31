"""Streaming best-server maps using the RSS and SINR definitions from
Sionna RT 2.2.1's `sionna/rt/radio_map_solvers/radio_map.py`.

Keep the strongest transmitter separate from the sum of all other powers.
Subtracting the strongest from a rounded total can erase weak interferers.
"""

import torch
from torch import Tensor


_NO_TX = torch.iinfo(torch.int64).max


class CoverageAccumulator:
    """Reduce disjoint transmitter batches to three vectors of length num_cells."""

    def __init__(self, num_cells: int, *, dtype: torch.dtype, device: torch.device | str) -> None:
        self._index = torch.full((num_cells,), _NO_TX, dtype=torch.int64, device=device)
        self._best = torch.zeros(num_cells, dtype=dtype, device=device)
        self._other = torch.zeros_like(self._best)

    def seed(self, index: Tensor, best: Tensor, other: Tensor) -> None:
        """Start from a frozen disjoint TX group with global row indices."""
        self._index.copy_(torch.where(index >= 0, index, _NO_TX))
        self._best.copy_(best)
        self._other.copy_(other)

    def add(self, rss: Tensor, indices: Tensor) -> None:
        """Merge RSS [batch, cells] in watts and global TX row indices [batch]."""
        if rss.ndim != 2 or rss.shape[1] != self._best.numel() or indices.shape != (rss.shape[0],):
            raise ValueError("Expected RSS [batch, cells] and transmitter indices [batch]")
        if rss.dtype != self._best.dtype or indices.dtype != torch.int64:
            raise TypeError("Expected RSS in the map dtype and int64 transmitter indices")
        if rss.device != self._best.device or indices.device != self._best.device:
            raise ValueError("RSS and transmitter indices must be on the map device")
        if rss.shape[0] == 0:
            return

        ordered, order = indices.sort()
        self._index, self._best, self._other = self._merge(
            rss.index_select(0, order), ordered, slice(None),
        )

    @torch.no_grad()
    def add_ordered_tile(self, powers: Tensor, indices: Tensor, tile: slice) -> None:
        """Consume a temporary RSS tile whose TX rows are in increasing scene order."""
        self._index[tile], self._best[tile], self._other[tile] = self._merge(powers, indices, tile)

    def _merge(self, powers: Tensor, indices: Tensor, tile: slice) -> tuple[Tensor, Tensor, Tensor]:
        previous = self._best[tile]
        winner = self._index[tile]
        other = self._other[tile]
        # max returns the first row for ties. Remove that power before summing.
        if powers.shape[0] == 1:
            best, index = powers[0], indices.expand_as(winner)
        else:
            best, row = powers.max(dim=0)
            index = indices[row]
            powers.scatter_(0, row[None, :], 0.)
            other = other + powers.sum(dim=0)

        return self._combine(winner, previous, other, index, best)

    @staticmethod
    def _combine(winner, previous, other, index, best):
        # The weaker of the two winners becomes an interferer.
        wins = (best > previous) | ((best == previous) & (index < winner))
        other = other + torch.where(wins, previous, best)
        return torch.where(wins, index, winner), torch.where(wins, best, previous), other

    @torch.no_grad()
    def merge_shard(self, shard: "CoverageAccumulator") -> None:
        """Gather one disjoint device's summary without overwriting its replay buffers."""
        device = self._best.device
        index = shard._index.to(device, non_blocking=True)
        best = shard._best.to(device, non_blocking=True)
        other = shard._other.to(device, non_blocking=True)
        self._index, self._best, self._other = self._combine(
            self._index, self._best, self._other + other, index, best,
        )

    @torch.no_grad()
    def _reduce(self) -> tuple[Tensor, Tensor, Tensor]:
        """Merge TX shards with three cell-sized reductions, including empty ranks."""
        import torch.distributed as dist

        if not dist.is_available() or not dist.is_initialized():
            raise RuntimeError("Distributed coverage requires an initialized process group")

        best = self._best.clone()
        dist.all_reduce(best, op=dist.ReduceOp.MAX)
        index = torch.where(self._best == best, self._index, _NO_TX)
        dist.all_reduce(index, op=dist.ReduceOp.MIN)
        # Exactly one shard contains the winning row. All others contribute
        # their local winners to interference as well.
        other = self._other + torch.where(self._index == index, 0., self._best)
        dist.all_reduce(other, op=dist.ReduceOp.SUM)
        return index, best, other

    def finish(
        self, noise: float, *, distributed: bool = False
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Return serving row, best RSS [W], interference [W] and linear SINR.

        Distributed inference requires the same cells and noise power on every
        rank of the default process group. Each TX belongs to exactly one rank.
        """
        index, best, other = self._reduce() if distributed else (self._index, self._best, self._other)
        cell_ind = torch.where(best > 0, index, -1).to(torch.int32)
        sinr = best / (other + noise).clamp_min(1e-30)
        return cell_ind, best, other, sinr
