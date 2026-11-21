"""System-level utility functions for scheduling, pathloss, and power allocation.

Follows `sionna/sys/utils.py` in Sionna 2.2.1 (kind a, plain PyTorch):

- `is_scheduled_in_slot`: check whether each user is allocated any resources in a slot;
- `get_pathloss`: compute all-pairs and serving-link pathloss from OFDM channel matrices;
- `spread_across_subcarriers`: distribute per-user transmit power uniformly across
  allocated subcarriers and streams.
"""

import torch
from torch import Tensor

from sionna_rs.phy.utils import insert_dims

__all__ = [
    "is_scheduled_in_slot",
    "get_pathloss",
    "spread_across_subcarriers",
]


def _check_all(predicate: Tensor, message: str) -> None:
    """Validate that every element of a Boolean tensor is true (compile-safe)."""
    cond = torch.all(predicate)
    if torch.compiler.is_compiling():
        # pylint: disable-next=protected-access
        torch._assert_async(cond, message)
    elif not bool(cond):
        raise ValueError(message)


def is_scheduled_in_slot(
    sinr: Tensor | None = None,
    num_allocated_re: Tensor | None = None,
) -> Tensor:
    """Determine whether each user is scheduled in a slot.

    Provide exactly one of:
    - `sinr`: `[..., num_ofdm_symbols, num_subcarriers, num_ut, num_streams_per_ut]`
    - `num_allocated_re`: `[..., num_ut]`

    Returns a Boolean tensor of shape `[..., num_ut]`.
    """
    if not ((sinr is not None) ^ (num_allocated_re is not None)):
        raise ValueError(
            "Exactly one of 'sinr' or 'num_allocated_re' is required as input"
        )

    if sinr is not None:
        return sinr.sum(dim=(-4, -3, -1)) > 0
    return num_allocated_re > 0


def get_pathloss(
    h_freq: Tensor,
    rx_tx_association: Tensor | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[Tensor, Tensor | None]:
    """Compute pathloss for all RX-TX pairs and, optionally, serving links.

    Parameters
    ----------
    h_freq : Tensor
        OFDM channel matrix of shape
        `[..., num_rx, num_rx_ant, num_tx, num_tx_ant, num_ofdm_symbols, num_subcarriers]`.
    rx_tx_association : Tensor | None
        Binary matrix `[num_rx, num_tx]` with 1 for serving links and 0 otherwise;
        must define exactly one serving link per user (`max(num_rx, num_tx)` ones).
    dtype : torch.dtype
        Real floating-point dtype for calculations and outputs.

    Returns
    -------
    pathloss_all_pairs : Tensor
        Linear pathloss `[..., num_rx, num_tx, num_ofdm_symbols]`.
    pathloss_serving_tx : Tensor | None
        Linear pathloss `[..., num_ut, num_ofdm_symbols]` for serving links,
        or `None` when `rx_tx_association` is `None`.
    """
    # Average channel power across RX antennas, TX antennas, and subcarriers.
    rx_power = torch.abs(h_freq).pow(2).to(dtype)
    rx_power = rx_power.mean(dim=(-1, -3, -5))  # [..., num_rx, num_tx, num_ofdm_symbols]
    pathloss_all_pairs = 1.0 / rx_power

    if rx_tx_association is None:
        return pathloss_all_pairs, None

    rx_tx_association = rx_tx_association.to(device=pathloss_all_pairs.device)
    _check_all(
        (rx_tx_association == 0) | (rx_tx_association == 1),
        "rx_tx_association must contain binary values",
    )

    # Depending on UL/DL direction, users correspond to either the RX or TX axis.
    num_ut = max(rx_tx_association.shape)
    _check_all(
        rx_tx_association.sum() == num_ut,
        "rx_tx_association must define exactly one serving link per user",
    )

    # Extract marked links in receiver-major order without a data-dependent output shape.
    association_flat = rx_tx_association.reshape(-1).to(torch.bool)
    flat_indices = torch.arange(association_flat.numel(), device=pathloss_all_pairs.device)
    sort_keys = torch.where(
        association_flat,
        flat_indices,
        flat_indices + association_flat.numel(),
    )
    serving_indices = torch.argsort(sort_keys)[:num_ut]

    pathloss_flat = pathloss_all_pairs.flatten(start_dim=-3, end_dim=-2)
    serving_indices = insert_dims(serving_indices, num_dims=pathloss_flat.dim() - 2, axis=0)
    serving_indices = serving_indices.unsqueeze(-1).expand(
        *pathloss_flat.shape[:-2], num_ut, pathloss_flat.shape[-1]
    )
    pathloss_serving_tx = torch.gather(pathloss_flat, dim=-2, index=serving_indices)

    return pathloss_all_pairs, pathloss_serving_tx


def spread_across_subcarriers(
    tx_power_per_ut: Tensor,
    is_scheduled: Tensor,
    num_tx: int | None = None,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Distribute per-user transmit power uniformly across allocated REs and streams.

    Parameters
    ----------
    tx_power_per_ut : Tensor
        Transmit power [W] of shape `[..., num_ofdm_sym, num_ut]`.
    is_scheduled : Tensor
        Boolean mask `[..., num_ofdm_sym, num_subcarriers, num_ut, num_streams_per_ut]`.
    num_tx : int | None
        Number of transmitters; defaults to `num_ut` (uplink).
    dtype : torch.dtype
        Real floating-point dtype for calculations and outputs.

    Returns
    -------
    tx_power : Tensor
        Transmit power [W] of shape
        `[..., num_tx, num_streams_per_tx, num_ofdm_sym, num_subcarriers]`.
    """
    tx_power_per_ut = tx_power_per_ut.to(dtype)
    is_scheduled = is_scheduled.to(device=tx_power_per_ut.device)

    num_ofdm_sym = is_scheduled.shape[-4]
    num_subcarriers = is_scheduled.shape[-3]
    num_ut = is_scheduled.shape[-2]
    num_streams_per_ut = is_scheduled.shape[-1]
    lbs = is_scheduled.dim() - 4

    if num_tx is None:
        num_tx = num_ut

    # [..., num_ofdm_sym, num_ut, num_subcarriers, num_streams_per_ut]
    is_scheduled = is_scheduled.permute(*range(lbs), lbs, lbs + 2, lbs + 1, lbs + 3)

    # Broadcast user power across subcarriers and streams, zeroing unscheduled REs.
    tx_power = insert_dims(tx_power_per_ut, 2, axis=-1)
    tx_power = tx_power.expand(*[-1] * (lbs + 2), num_subcarriers, num_streams_per_ut)
    zero = torch.zeros(1, dtype=dtype, device=tx_power.device)
    tx_power = torch.where(is_scheduled, tx_power, zero)

    # Divide evenly across each user's allocated resources in each OFDM symbol.
    num_allocated_re = is_scheduled.to(torch.int32).sum(dim=(-2, -1))  # [..., num_ofdm_sym, num_ut]
    num_allocated_re = insert_dims(num_allocated_re, 2, axis=-1)
    tx_power = torch.where(
        num_allocated_re > 0,
        tx_power / num_allocated_re.to(dtype),
        zero,
    )

    # [..., num_ut, num_streams_per_ut, num_ofdm_sym, num_subcarriers]
    tx_power = tx_power.permute(*range(lbs), lbs + 1, lbs + 3, lbs, lbs + 2)
    # [..., num_tx, num_streams_per_tx, num_ofdm_sym, num_subcarriers]
    return tx_power.reshape(*tx_power.shape[:-4], num_tx, -1, num_ofdm_sym, num_subcarriers)
