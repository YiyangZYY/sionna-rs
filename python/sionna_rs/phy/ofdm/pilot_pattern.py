"""Pilot patterns for OFDM resource grids.

Follows `PilotPattern`, `EmptyPilotPattern` and `KroneckerPilotPattern` in
Sionna 2.2.1's `sionna/phy/ofdm/pilot_pattern.py` (kind py, PyTorch/NumPy).
Plotting (`show`) is not ported yet.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

import numpy as np
import torch
from torch import Tensor, nn

from sionna_rs.phy.mapping import QAMSource

if TYPE_CHECKING:
    from sionna_rs.phy.ofdm.resource_grid import ResourceGrid

__all__ = ["PilotPattern", "EmptyPilotPattern", "KroneckerPilotPattern"]


class PilotPattern(nn.Module):
    """Defines pilot locations (`mask`) and symbols (`pilots`) for a `ResourceGrid`.

    :param mask: `[num_tx, num_streams_per_tx, num_ofdm_symbols, num_effective_subcarriers]`
        binary mask indicating resource elements reserved for pilots.
    :param pilots: `[num_tx, num_streams_per_tx, num_pilots]` complex pilot symbols.
    :param normalize: if True, normalize `pilots` to unit average energy along
        the last axis on read.
    :param dtype: complex dtype for `pilots` (`torch.complex64` or `torch.complex128`).
    :param device: device for buffers.
    """

    def __init__(self, mask: np.ndarray | Tensor, pilots: np.ndarray | Tensor,
                 normalize: bool = False, dtype: torch.dtype = torch.complex64,
                 device: torch.device | str | None = None):
        super().__init__()
        self._dtype = dtype
        self._device = device
        mask_t = (mask.to(dtype=torch.int32, device=device)
                  if isinstance(mask, Tensor)
                  else torch.as_tensor(mask, dtype=torch.int32, device=device))
        self.register_buffer("_mask", mask_t)
        self.register_buffer("_pilots", None)
        self.pilots = pilots
        self.normalize = normalize
        self._check_settings()

    @property
    def num_tx(self) -> int:
        return int(self._mask.shape[0])

    @property
    def num_streams_per_tx(self) -> int:
        return int(self._mask.shape[1])

    @property
    def num_ofdm_symbols(self) -> int:
        return int(self._mask.shape[2])

    @property
    def num_effective_subcarriers(self) -> int:
        return int(self._mask.shape[3])

    @property
    def num_pilot_symbols(self) -> int:
        return int(self._pilots.shape[-1])

    @property
    def num_data_symbols(self) -> int:
        return int(self._mask.shape[-1] * self._mask.shape[-2] - self.num_pilot_symbols)

    @property
    def normalize(self) -> bool:
        return self._normalize

    @normalize.setter
    def normalize(self, value: bool) -> None:
        self._normalize = bool(value)

    @property
    def mask(self) -> Tensor:
        return self._mask

    @property
    def pilots(self) -> Tensor:
        if self._normalize and self._pilots.shape[-1] > 0:
            scale = self._pilots.abs().square().mean(dim=-1, keepdim=True).rsqrt()
            return self._pilots * scale.to(self._pilots.dtype)
        return self._pilots

    @pilots.setter
    def pilots(self, value: np.ndarray | Tensor) -> None:
        dev = self._mask.device
        t = (value.to(dtype=self._dtype, device=dev)
             if isinstance(value, Tensor)
             else torch.as_tensor(value, dtype=self._dtype, device=dev))
        self.register_buffer("_pilots", t)

    def _check_settings(self) -> None:
        if self._mask.dim() != 4:
            raise ValueError("`mask` must have four dimensions.")
        if self._pilots.dim() != 3:
            raise ValueError("`pilots` must have three dimensions.")
        if self._mask.shape[:2] != self._pilots.shape[:2]:
            raise ValueError("The first two dimensions of `mask` and `pilots` must be equal.")
        num_pilots = self._mask.sum(dim=(-2, -1))
        if int(num_pilots.min()) != int(num_pilots.max()):
            raise ValueError(
                "The number of nonzero elements in `mask` must be identical across transmitters and streams."
            )
        if self.num_pilot_symbols != int(num_pilots.max()):
            raise ValueError(
                "The last dimension of `pilots` must equal the number of nonzero entries in `mask`."
            )

    def show(self, tx_ind: int | list[int] | None = None,
             stream_ind: int | list[int] | None = None,
             show_pilot_ind: bool = False) -> list:
        """Visualize the pilot patterns for selected transmitters and streams."""
        import matplotlib.pyplot as plt
        from matplotlib import colors

        mask = self.mask.cpu().numpy()
        pilots = self.pilots.cpu().numpy()
        tx_list = list(range(self.num_tx)) if tx_ind is None else (
            tx_ind if isinstance(tx_ind, list) else [tx_ind]
        )
        st_list = list(range(self.num_streams_per_tx)) if stream_ind is None else (
            stream_ind if isinstance(stream_ind, list) else [stream_ind]
        )
        figs = []
        for i in tx_list:
            for j in st_list:
                q = np.zeros_like(mask[0, 0])
                q[np.where(mask[i, j])] = (np.abs(pilots[i, j]) == 0) + 1
                fig = plt.figure()
                ax = fig.add_subplot(111)
                ax.set_title(f"TX {i} - Stream {j}")
                ax.set_xlabel("OFDM Symbol")
                ax.set_ylabel("Subcarrier Index")
                ax.set_xticks(range(0, q.shape[0]))
                cmap = plt.cm.tab20c
                b = np.arange(0, 4)
                norm = colors.BoundaryNorm(b, cmap.N)
                im = ax.imshow(np.transpose(q), interpolation="nearest", origin="lower",
                               aspect="auto", norm=norm, cmap=cmap)
                cbar = fig.colorbar(im, ax=ax)
                cbar.set_ticks(b[:-1] + 0.5)
                cbar.set_ticklabels(["Data", "Pilots", "Masked"])
                if show_pilot_ind:
                    c = 0
                    for t in range(self.num_ofdm_symbols):
                        for k in range(self.num_effective_subcarriers):
                            if mask[i, j][t, k]:
                                if np.abs(pilots[i, j, c]) > 0:
                                    ax.annotate(str(c), (t, k))
                                c += 1
                figs.append(fig)
        return figs


class EmptyPilotPattern(PilotPattern):
    """A `PilotPattern` with no pilots."""

    def __init__(self, num_tx: int, num_streams_per_tx: int, num_ofdm_symbols: int,
                 num_effective_subcarriers: int, dtype: torch.dtype = torch.complex64,
                 device: torch.device | str | None = None):
        if num_tx <= 0 or num_streams_per_tx <= 0 or num_ofdm_symbols <= 0 or num_effective_subcarriers <= 0:
            raise ValueError("All grid dimensions must be positive.")
        mask = torch.zeros(num_tx, num_streams_per_tx, num_ofdm_symbols, num_effective_subcarriers,
                           dtype=torch.int32, device=device)
        pilots = torch.zeros(num_tx, num_streams_per_tx, 0, dtype=dtype, device=device)
        super().__init__(mask, pilots, normalize=False, dtype=dtype, device=device)


class KroneckerPilotPattern(PilotPattern):
    """Orthogonal pilot pattern with frequency-time Kronecker structure.

    Allocates non-overlapping QPSK pilot sequences across transmitters and
    streams on `pilot_ofdm_symbol_indices`. Requires `num_effective_subcarriers`
    to be divisible by `num_tx * num_streams_per_tx`.
    """

    def __init__(self, resource_grid: ResourceGrid, pilot_ofdm_symbol_indices: Sequence[int],
                 normalize: bool = True, dtype: torch.dtype = torch.complex64,
                 device: torch.device | str | None = None,
                 generator: torch.Generator | None = None):
        num_tx = resource_grid.num_tx
        num_streams = resource_grid.num_streams_per_tx
        num_ofdm = resource_grid.num_ofdm_symbols
        num_eff = resource_grid.num_effective_subcarriers
        pilot_sym_idx = list(pilot_ofdm_symbol_indices)
        num_pilot_syms = len(pilot_sym_idx)
        num_seq = num_tx * num_streams

        if num_eff % num_seq != 0:
            raise ValueError(
                "`num_effective_subcarriers` must be an integer multiple of "
                "`num_tx * num_streams_per_tx`."
            )
        num_pilots_per_sym = num_eff // num_seq

        mask = torch.zeros(num_tx, num_streams, num_ofdm, num_eff,
                           dtype=torch.int32, device=device)
        mask[:, :, pilot_sym_idx, :] = 1

        pilots = torch.zeros(num_tx, num_streams, num_pilot_syms, num_eff,
                             dtype=dtype, device=device)
        qam_source = QAMSource(2, dtype=dtype, device=device, generator=generator)
        for i in range(num_tx):
            for j in range(num_streams):
                p = qam_source((num_pilot_syms, num_pilots_per_sym))
                pilots[i, j, :, i * num_streams + j::num_seq] = p

        pilots = pilots.reshape(num_tx, num_streams, -1)
        super().__init__(mask, pilots, normalize=normalize, dtype=dtype, device=device)
