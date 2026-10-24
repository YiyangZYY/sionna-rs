"""OFDM transmit precoding: `RZFPrecoder`, `PrecodedChannel`, `RZFPrecodedChannel`,
`CBFPrecodedChannel`, and `EyePrecodedChannel`.

Follows `sionna/phy/ofdm/precoding.py` in Sionna 2.2.1 (kind a, plain PyTorch).
"""

import torch
from torch import Tensor, nn

from sionna_rs.phy.mimo import (
    StreamManagement,
    cbf_precoding_matrix,
    rzf_precoder,
    rzf_precoding_matrix,
)
from sionna_rs.phy.ofdm.resource_grid import RemoveNulledSubcarriers, ResourceGrid

__all__ = [
    "RZFPrecoder",
    "PrecodedChannel",
    "RZFPrecodedChannel",
    "CBFPrecodedChannel",
    "EyePrecodedChannel",
]


def _gather_desired_channels(h: Tensor, precoding_ind: Tensor) -> Tensor:
    """Gathers per-TX intended receiver channels into
    `[B, num_tx, S_ofdm, F, num_rx_per_tx * num_rx_ant, num_tx_ant]`."""
    # h: [B, num_rx, num_rx_ant, num_tx, num_tx_ant, S_ofdm, F]
    h_pc = h.permute(3, 1, 2, 4, 5, 6, 0)
    num_tx = h_pc.shape[0]
    ind = precoding_ind.to(h.device)
    h_des = torch.stack([h_pc[i, ind[i]] for i in range(num_tx)], dim=0)
    h_des = h_des.flatten(1, 2)
    return h_des.permute(5, 0, 3, 4, 1, 2)


def _effective_channel(h: Tensor, g: Tensor, remove_nulled: RemoveNulledSubcarriers) -> Tensor:
    """Computes `H @ G` (`[B, num_rx, num_rx_ant, num_tx, num_streams_per_tx, S_ofdm, F_eff]`)."""
    h_p = h.permute(0, 1, 3, 5, 6, 2, 4).to(dtype=g.dtype)
    h_eff = torch.einsum("brtofxy,btofys->brtofxs", h_p, g)
    h_eff = h_eff.permute(0, 1, 5, 2, 6, 3, 4)
    return remove_nulled(h_eff)


class RZFPrecoder(nn.Module):
    """Regularized zero-forcing (RZF) precoding for OFDM resource grids."""

    def __init__(
        self,
        resource_grid: ResourceGrid,
        stream_management: StreamManagement,
        return_effective_channel: bool = False,
    ) -> None:
        super().__init__()
        if not isinstance(resource_grid, ResourceGrid):
            raise TypeError("`resource_grid` must be an instance of ResourceGrid.")
        if not isinstance(stream_management, StreamManagement):
            raise TypeError("`stream_management` must be an instance of StreamManagement.")
        self._resource_grid = resource_grid
        self._stream_management = stream_management
        self._return_effective_channel = return_effective_channel
        self._remove_nulled = RemoveNulledSubcarriers(resource_grid)
        self.register_buffer(
            "_precoding_ind",
            torch.as_tensor(stream_management.precoding_ind, dtype=torch.int64),
            persistent=False,
        )

    def forward(
        self,
        x: Tensor,
        h: Tensor,
        alpha: float | Tensor = 0.0,
    ) -> Tensor | tuple[Tensor, Tensor]:
        cdtype = x.dtype
        rdtype = x.real.dtype
        x_p = x.permute(0, 1, 3, 4, 2)
        h_des = _gather_desired_channels(h, self._precoding_ind).to(dtype=cdtype)

        alpha_t = torch.as_tensor(alpha, dtype=rdtype, device=x.device)
        while alpha_t.ndim < 4:
            alpha_t = alpha_t.unsqueeze(0)

        x_precoded, g = rzf_precoder(x_p, h_des, alpha=alpha_t, return_precoding_matrix=True)
        x_precoded = x_precoded.permute(0, 1, 4, 2, 3)

        if self._return_effective_channel:
            return x_precoded, _effective_channel(h, g, self._remove_nulled)
        return x_precoded


class PrecodedChannel(nn.Module):
    """Abstract base class for effective OFDM channels after spatial precoding
    and stream power allocation."""

    def __init__(
        self,
        resource_grid: ResourceGrid,
        stream_management: StreamManagement,
    ) -> None:
        super().__init__()
        if not isinstance(resource_grid, ResourceGrid):
            raise TypeError("`resource_grid` must be an instance of ResourceGrid.")
        if not isinstance(stream_management, StreamManagement):
            raise TypeError("`stream_management` must be an instance of StreamManagement.")
        self._resource_grid = resource_grid
        self._stream_management = stream_management
        self._remove_nulled = RemoveNulledSubcarriers(resource_grid)
        self.register_buffer(
            "_precoding_ind",
            torch.as_tensor(stream_management.precoding_ind, dtype=torch.int64),
            persistent=False,
        )

    def get_desired_channels(self, h_hat: Tensor) -> Tensor:
        h_des = _gather_desired_channels(h_hat, self._precoding_ind)
        if h_des.shape[-2] != self._stream_management.num_streams_per_tx:
            raise ValueError(
                "The required number of streams per transmitter does not match the channel dimensions"
            )
        return h_des

    def compute_effective_channel(self, h: Tensor, g: Tensor) -> Tensor:
        return _effective_channel(h, g, self._remove_nulled)

    def apply_tx_power(self, g: Tensor, tx_power: Tensor) -> Tensor:
        p = torch.as_tensor(tx_power, dtype=g.real.dtype, device=g.device)
        while p.ndim < 6:
            p = p.unsqueeze(-1)
        p = p.permute(0, 1, 3, 4, 5, 2).broadcast_to(g.shape)
        return p.sqrt().to(dtype=g.dtype) * g

    def forward(
        self,
        h: Tensor,
        tx_power: Tensor,
        h_hat: Tensor | None = None,
        **kwargs,
    ) -> Tensor:
        raise NotImplementedError


class RZFPrecodedChannel(PrecodedChannel):
    """Effective OFDM channel after RZF precoding and power allocation."""

    def forward(
        self,
        h: Tensor,
        tx_power: Tensor,
        h_hat: Tensor | None = None,
        alpha: float | Tensor = 0.0,
    ) -> Tensor:
        h_des = self.get_desired_channels(h if h_hat is None else h_hat)
        alpha_t = torch.as_tensor(alpha, dtype=h.real.dtype, device=h.device)
        while alpha_t.ndim < 4:
            alpha_t = alpha_t.unsqueeze(-1)
        alpha_t = alpha_t.broadcast_to(h_des.shape[:4])
        g = rzf_precoding_matrix(h_des, alpha=alpha_t)
        g = self.apply_tx_power(g, tx_power)
        return self.compute_effective_channel(h, g)


class CBFPrecodedChannel(PrecodedChannel):
    """Effective OFDM channel after conjugate beamforming (CBF) and power allocation."""

    def forward(
        self,
        h: Tensor,
        tx_power: Tensor,
        h_hat: Tensor | None = None,
    ) -> Tensor:
        h_des = self.get_desired_channels(h if h_hat is None else h_hat)
        g = cbf_precoding_matrix(h_des)
        g = self.apply_tx_power(g, tx_power)
        return self.compute_effective_channel(h, g)


class EyePrecodedChannel(PrecodedChannel):
    """Effective OFDM channel with identity precoding (power allocation only)."""

    def forward(self, h: Tensor, tx_power: Tensor) -> Tensor:
        b, _, _, num_tx, num_tx_ant, s_ofdm, fft = h.shape
        g = torch.eye(num_tx_ant, dtype=h.dtype, device=h.device).expand(
            b, num_tx, s_ofdm, fft, num_tx_ant, num_tx_ant
        )
        g = self.apply_tx_power(g, tx_power)
        return self.compute_effective_channel(h, g)
