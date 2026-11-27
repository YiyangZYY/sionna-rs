"""Scheduling algorithms for Sionna SYS.

Follows `PFSchedulerSUMIMO` in Sionna 2.2.1's `sionna/sys/scheduling.py`
(kind a, plain PyTorch).

Proportional-fairness (PF) single-user MIMO scheduler (Jalali et al., 2000):
each time-frequency resource is assigned to ``argmax_u R_tilde_t(u, i) / T_{t-1}(u)``,
with geometrically discounted average throughput
``T_t(u) = beta * T_{t-1}(u) + (1 - beta) * R_t(u)``.
"""

from collections.abc import Sequence

import torch
from torch import Tensor, nn

from sionna_rs._ops.sys import scheduling as _sched_ops
from sionna_rs.phy.utils import insert_dims

__all__ = ["PFSchedulerSUMIMO"]

Device = torch.device | str | None


class PFSchedulerSUMIMO(nn.Module):
    """Proportional fairness (PF) scheduler for single-user MIMO systems.

    At each slot, updates the discounted average achieved rate per user and
    schedules the user with the highest PF metric on every time-frequency
    resource, assigning all `num_streams_per_ut` streams to that user.

    :param num_ut: Number of user terminals.
    :param num_freq_res: Number of frequency resources (e.g., PRBs).
    :param num_ofdm_sym: Number of OFDM symbols per slot.
    :param batch_size: Batch shape (int, sequence of ints, or `None` for `[]`).
    :param num_streams_per_ut: Number of spatial streams per scheduled user.
    :param beta: Discount factor in `(0, 1)` for time-averaged achieved rate.
    :param dtype: Floating-point dtype for internal state and metrics.
    :param device: Device for internal state buffers.
    """

    def __init__(
        self,
        num_ut: int,
        num_freq_res: int,
        num_ofdm_sym: int,
        batch_size: Sequence[int] | int | None = None,
        num_streams_per_ut: int = 1,
        beta: float = 0.98,
        dtype: torch.dtype = torch.float32,
        device: Device = None,
    ) -> None:
        super().__init__()

        if batch_size is None:
            batch_shape: list[int] = []
        elif isinstance(batch_size, int):
            batch_shape = [batch_size]
        else:
            batch_shape = list(batch_size)

        self._batch_size = batch_shape
        self._num_ut = int(num_ut)
        self._num_freq_res = int(num_freq_res)
        self._num_ofdm_sym = int(num_ofdm_sym)
        self._num_streams_per_ut = int(num_streams_per_ut)

        if not 0.0 < beta < 1.0:
            raise ValueError("Discount factor 'beta' must be within (0, 1)")
        self._beta_value = float(beta)

        # Internal state buffers (non-persistent, tracked by .to())
        self.register_buffer(
            "_rate_achieved_past",
            torch.ones(batch_shape + [self._num_ut], dtype=dtype, device=device),
            persistent=False,
        )
        self.register_buffer(
            "_pf_metric",
            torch.zeros(
                batch_shape + [self._num_ofdm_sym, self._num_freq_res, self._num_ut],
                dtype=dtype,
                device=device,
            ),
            persistent=False,
        )

    @property
    def dtype(self) -> torch.dtype:
        """Floating-point dtype of internal state buffers."""
        return self._rate_achieved_past.dtype

    @property
    def device(self) -> torch.device:
        """Device of internal state buffers."""
        return self._rate_achieved_past.device

    @property
    def rate_achieved_past(self) -> Tensor:
        """`[batch_size, num_ut]` discounted time-averaged achieved rate."""
        return self._rate_achieved_past

    @property
    def pf_metric(self) -> Tensor:
        """`[batch_size, num_ofdm_sym, num_freq_res, num_ut]` PF metric from the last slot."""
        return self._pf_metric

    @property
    def beta(self) -> float:
        """Discount factor in `(0, 1)` for time-averaged achieved rate."""
        return self._beta_value

    @beta.setter
    def beta(self, value: float) -> None:
        if not 0.0 < value < 1.0:
            raise ValueError("Discount factor 'beta' must be within (0, 1)")
        self._beta_value = float(value)

    def reset(self) -> None:
        """Reset `rate_achieved_past` to ones and `pf_metric` to zeros."""
        self._rate_achieved_past.fill_(1.0)
        self._pf_metric.zero_()

    def forward(
        self,
        rate_last_slot: Tensor,
        rate_achievable_curr_slot: Tensor,
    ) -> Tensor:
        """Compute scheduling decisions for the current slot.

        :param rate_last_slot: `[batch_size, num_ut]` rate achieved in the last slot.
        :param rate_achievable_curr_slot: `[batch_size, num_ofdm_sym, num_freq_res, num_ut]`
            achievable rate per resource in the current slot.
        :return: `[batch_size, num_ofdm_sym, num_freq_res, num_ut, num_streams_per_ut]`
            boolean scheduling mask.
        """
        expected_last = self._batch_size + [self._num_ut]
        if list(rate_last_slot.shape) != expected_last:
            raise ValueError(
                f"Inconsistent 'rate_last_slot' shape: expected "
                f"{expected_last}, got {list(rate_last_slot.shape)}"
            )

        expected_curr = self._batch_size + [
            self._num_ofdm_sym,
            self._num_freq_res,
            self._num_ut,
        ]
        if list(rate_achievable_curr_slot.shape) != expected_curr:
            raise ValueError(
                f"Inconsistent 'rate_achievable_curr_slot' shape: expected "
                f"{expected_curr}, got {list(rate_achievable_curr_slot.shape)}"
            )

        dtype, device = self._rate_achieved_past.dtype, self._rate_achieved_past.device
        rate_last = rate_last_slot.to(dtype=dtype, device=device)  # [..., num_ut]
        rate_curr = rate_achievable_curr_slot.to(
            dtype=dtype, device=device
        )  # [..., num_ofdm_sym, num_freq_res, num_ut]

        # Update geometrically discounted average achieved rate.
        beta = self._beta_value
        if (
            not rate_last.requires_grad
            and not rate_curr.requires_grad
            and _sched_ops.runs(rate_last, rate_curr, self._rate_achieved_past)
        ):
            is_scheduled, rate_past_new, pf_metric = _sched_ops.pf_schedule_sumimo(
                rate_last,
                rate_curr,
                self._rate_achieved_past,
                beta,
                self._num_streams_per_ut,
            )
            self._rate_achieved_past.copy_(rate_past_new)
            self._pf_metric.copy_(pf_metric)
            return is_scheduled

        rate_past_new = beta * self._rate_achieved_past + (1.0 - beta) * rate_last
        self._rate_achieved_past.copy_(rate_past_new)

        # Compute and store PF metric: R_tilde(u, i) / T(u).
        rate_past_expanded = insert_dims(rate_past_new, 2, axis=-2)  # [..., 1, 1, num_ut]
        pf_metric = rate_curr / rate_past_expanded  # [..., num_ofdm_sym, num_freq_res, num_ut]
        self._pf_metric.copy_(pf_metric)

        # Assign each time-frequency resource to the user with the highest PF metric.
        scheduled_ut = torch.argmax(self._pf_metric, dim=-1)  # [..., num_ofdm_sym, num_freq_res]
        is_scheduled = torch.nn.functional.one_hot(
            scheduled_ut, num_classes=self._num_ut
        ).unsqueeze(-1)  # [..., num_ofdm_sym, num_freq_res, num_ut, 1]
        is_scheduled = is_scheduled.expand(
            *is_scheduled.shape[:-1], self._num_streams_per_ut
        )  # [..., num_ofdm_sym, num_freq_res, num_ut, num_streams_per_ut]

        return is_scheduled.to(torch.bool)
