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

        # max returns the first row for ties, so put the lowest TX index first.
        if rss.shape[0] == 1:
            best, index = rss[0], indices.expand_as(self._index)
        else:
            ordered, order = indices.sort()
            powers = rss.index_select(0, order)
            best, row = powers.max(dim=0)
            index = ordered[row]
            powers.scatter_(0, row[None, :], 0.)
            self._other = self._other + powers.sum(dim=0)

        # The weaker of the two winners becomes an interferer.
        wins = (best > self._best) | ((best == self._best) & (index < self._index))
        self._other = self._other + torch.where(wins, self._best, best)
        self._best = torch.where(wins, best, self._best)
        self._index = torch.where(wins, index, self._index)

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
