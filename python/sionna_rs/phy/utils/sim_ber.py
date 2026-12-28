"""The Monte-Carlo BER and BLER sweep.

Follows `sim_ber` in Sionna 2.2.1's `sionna/phy/utils/misc.py` (kind py: it
drives the blocks, which do the work).
"""

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import IntEnum

import numpy as np
import torch
from torch import Tensor

from sionna_rs.phy.utils.checkpoint import SimCheckpoint, SweepFile
from sionna_rs.phy.utils.metrics import count_block_errors, count_errors
from sionna_rs.phy.utils.misc import hard_decisions

__all__ = ["sim_ber", "SimStats", "SimStatus"]


class SimStatus(IntEnum):
    """Why a given Eb/N0 point stopped."""

    NOT_RUN = 0
    REACHED_TARGET_BIT_ERRORS = 1
    REACHED_TARGET_BLOCK_ERRORS = 2
    REACHED_MAX_ITER = 3
    NO_ERRORS = 4  # error free, so early stopping ends the sweep
    REACHED_TARGET_BER = 5
    REACHED_TARGET_BLER = 6
    STOPPED_BY_CALLBACK = 7
    INTERRUPTED = 8
    NEXT_BY_CALLBACK = 9


@dataclass(frozen=True)
class SimStats:
    """Per-point counts and stopping reasons from `sim_ber(return_stats=True)`.

    Counts are CPU int64 vectors in sweep order, like the callback arguments.
    `iterations` counts completed batches. A skipped point has zero counts and
    status `SimStatus.NOT_RUN`. Use `nb_blocks > 0` to select measured rates.
    """

    bit_errors: Tensor
    block_errors: Tensor
    nb_bits: Tensor
    nb_blocks: Tensor
    iterations: Tensor
    status: tuple[SimStatus, ...]
    _fixed_sample: bool

    def bler_interval(self, confidence_level: float = 0.95) -> tuple[Tensor, Tensor]:
        """Two-sided, pointwise Clopper–Pearson intervals for BLER.

        Returns lower and upper CPU float64 vectors with NaN for unmeasured
        points. Assumes a predetermined block count per point and independent,
        identically distributed block outcomes. Blocks sharing a fading draw
        can violate independence. Coverage applies to each point separately.

        Error-count targets, callbacks and interruptions can adapt the sample
        size within a point, so these sweeps are rejected. Early stopping
        between points is allowed when each point uses fresh independent draws.
        """
        if not 0 < confidence_level < 1:
            raise ValueError("confidence_level must be between 0 and 1")
        if not self._fixed_sample:
            raise ValueError("BLER intervals require a fixed sample size per point. "
                             "Run without error-count targets, callbacks or interruptions.")

        from scipy.special import betainccinv, betaincinv

        # Invert the two binomial tails. With zero errors the lower bound
        # is exactly 0, and with zero successes the upper bound is exactly 1.
        tail = (1 - confidence_level) / 2
        errors = self.block_errors.numpy()
        blocks = self.nb_blocks.numpy()
        correct = blocks - errors
        lower = np.zeros(errors.shape)
        upper = np.ones(errors.shape)
        mask = errors > 0
        lower[mask] = betaincinv(errors[mask], correct[mask] + 1, tail)
        mask = correct > 0
        upper[mask] = betainccinv(errors[mask] + 1, correct[mask], tail)
        lower[blocks == 0] = upper[blocks == 0] = np.nan
        return torch.from_numpy(lower), torch.from_numpy(upper)


_HEADER = (f"{'EbNo [dB]':>10}{'BER':>12}{'BLER':>12}{'bit errors':>13}{'bits':>13}"
           f"{'block errors':>15}{'blocks':>13}{'time [s]':>11}{'status':>28}")


def _row(ebno_db: float, bit_err: int, blk_err: int, n_bits: int, n_blocks: int,
         secs: float, status: SimStatus) -> str:
    ber = bit_err / n_bits if n_bits else 0.0
    bler = blk_err / n_blocks if n_blocks else 0.0
    return (f"{ebno_db:>10.3f}{ber:>12.4e}{bler:>12.4e}{bit_err:>13d}{n_bits:>13d}"
            f"{blk_err:>15d}{n_blocks:>13d}{secs:>11.1f}{status.name:>28}")


def sim_ber(
    mc_fun: Callable[..., tuple[Tensor, Tensor]],
    ebno_dbs: Sequence[float] | np.ndarray | Tensor,
    batch_size: int,
    max_mc_iter: int,
    soft_estimates: bool = False,
    num_target_bit_errors: int | None = None,
    num_target_block_errors: int | None = None,
    target_ber: float | None = None,
    target_bler: float | None = None,
    early_stop: bool = True,
    verbose: bool = True,
    forward_keyboard_interrupt: bool = True,
    callback: Callable | None = None,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str | None = None,
    *,
    return_stats: bool = False,
    checkpoint: SimCheckpoint | None = None,
) -> tuple[Tensor, Tensor] | tuple[Tensor, Tensor, SimStats]:
    """Simulates `mc_fun` over `ebno_dbs` and returns the BER and BLER at each point.

    At every Eb/N0, batches of `batch_size` run until enough errors have been
    counted or `max_mc_iter` batches are done; the sweep itself stops early at
    the first point that is error free or that meets `target_ber` / `target_bler`.

    :param mc_fun: called as `mc_fun(batch_size=..., ebno_db=...)`, returning the
        transmitted bits and the receiver's estimate, both of the same shape.
        Blocks are the rows along the last axis.
    :param soft_estimates: the second return value is LLRs, to be hard-decided here.
    :param num_target_bit_errors, num_target_block_errors: move to the next point
        once a count is reached.
    :param target_ber, target_bler: end the sweep at the first point below these;
        they need `early_stop`.
    :param callback: called as `callback(mc_iter, snr_idx, ebno_dbs, bit_errors,
        block_errors, nb_bits, nb_blocks)`; returning `"next"` moves to the next
        point and `"stop"` ends the sweep.
    :param device: device of the Eb/N0 points and rates. Uses the input tensor's
        device by default.
    :param return_stats: append a `SimStats` with counts, completed batches,
        stopping reasons and optional fixed-sample BLER intervals.
    :param checkpoint: optional local progress file for stateless simulations
        using PyTorch generators. Resuming restores their states. Callbacks
        are unsupported because their internal state cannot be replayed.
    :return: `(ber, bler)` or `(ber, bler, stats)`. Both rate vectors have
        shape `[len(ebno_dbs)]`. Points not reached hold zero.
    """
    if not isinstance(return_stats, bool):
        raise TypeError("return_stats must be bool")
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    if max_mc_iter <= 0:
        raise ValueError(f"max_mc_iter must be positive, got {max_mc_iter}")
    if not early_stop and (target_ber is not None or target_bler is not None):
        print("Warning: target_ber and target_bler are ignored without early_stop.")

    ebno_dbs = torch.as_tensor(ebno_dbs, dtype=dtype, device=device).detach()
    if ebno_dbs.ndim != 1:
        raise ValueError("ebno_dbs must be one-dimensional")
    num_points = ebno_dbs.shape[0]
    totals = np.zeros((num_points, 5), np.int64)
    bit_errors, block_errors, nb_bits, nb_blocks, iterations = totals.T
    status = [SimStatus.NOT_RUN] * num_points

    def counts() -> tuple[Tensor, ...]:
        return tuple(torch.from_numpy(a.copy()) for a in (bit_errors, block_errors, nb_bits, nb_blocks))

    progress = None
    first = 0
    if checkpoint is not None:
        if not isinstance(checkpoint, SimCheckpoint):
            raise TypeError("checkpoint must be a SimCheckpoint")
        if callback is not None:
            raise ValueError("checkpointing does not support a callback")
        config = getattr(mc_fun, "_sweep_config", None)
        progress = SweepFile(
            checkpoint, ebno_dbs, link=config() if config else None,
            batch_size=batch_size, max_mc_iter=max_mc_iter,
            soft_estimates=soft_estimates, early_stop=early_stop, target_ber=target_ber,
            target_bler=target_bler, num_target_bit_errors=num_target_bit_errors,
            num_target_block_errors=num_target_block_errors,
        )
        first = progress.start(totals, status)

    snr_idx = first
    try:
        for snr_idx in range(first, num_points):
            start = time.perf_counter()
            stop_sweep = False
            for mc_iter in range(int(iterations[snr_idx]), max_mc_iter):
                with torch.no_grad():
                    b, b_hat = mc_fun(batch_size=batch_size, ebno_db=ebno_dbs[snr_idx])
                if not (isinstance(b, Tensor) and isinstance(b_hat, Tensor)):
                    raise TypeError("mc_fun must return two tensors")
                if b.ndim == 0 or b.numel() == 0:
                    raise ValueError("mc_fun must return a non-empty bit dimension")
                if soft_estimates:
                    b_hat = hard_decisions(b_hat)

                # Finish both reductions before recording a batch. An interrupt
                # during a device synchronisation must leave the counts aligned.
                totals[snr_idx] += (int(count_errors(b, b_hat)), int(count_block_errors(b, b_hat)),
                                    b.numel(), b.numel() // b.shape[-1], 1)

                if callback is not None:
                    action = callback(mc_iter, snr_idx, ebno_dbs, *counts())
                    if action in ("next", "stop"):
                        stop_sweep = action == "stop"
                        status[snr_idx] = SimStatus.STOPPED_BY_CALLBACK if stop_sweep else SimStatus.NEXT_BY_CALLBACK
                        break

                if num_target_bit_errors is not None and bit_errors[snr_idx] >= num_target_bit_errors:
                    status[snr_idx] = SimStatus.REACHED_TARGET_BIT_ERRORS
                    break
                if num_target_block_errors is not None and block_errors[snr_idx] >= num_target_block_errors:
                    status[snr_idx] = SimStatus.REACHED_TARGET_BLOCK_ERRORS
                    break
                if progress is not None and mc_iter + 1 < max_mc_iter and (mc_iter + 1) % progress.every == 0:
                    progress.save(snr_idx, totals, status)
            else:
                status[snr_idx] = SimStatus.REACHED_MAX_ITER

            # A count target ends the current point. Its measured rate can
            # still end the entire sweep. Honour explicit callback actions.
            if early_stop and status[snr_idx] not in (SimStatus.STOPPED_BY_CALLBACK, SimStatus.NEXT_BY_CALLBACK):
                ber_i = bit_errors[snr_idx] / nb_bits[snr_idx]
                bler_i = block_errors[snr_idx] / nb_blocks[snr_idx]
                if bit_errors[snr_idx] == 0 and block_errors[snr_idx] == 0:
                    status[snr_idx], stop_sweep = SimStatus.NO_ERRORS, True
                elif target_ber is not None and ber_i < target_ber:
                    status[snr_idx], stop_sweep = SimStatus.REACHED_TARGET_BER, True
                elif target_bler is not None and bler_i < target_bler:
                    status[snr_idx], stop_sweep = SimStatus.REACHED_TARGET_BLER, True

            if progress is not None:
                progress.save(num_points if stop_sweep else snr_idx + 1, totals, status)

            if verbose:
                if snr_idx == first:
                    print(_HEADER)
                    print("-" * len(_HEADER))
                print(_row(float(ebno_dbs[snr_idx]), int(bit_errors[snr_idx]), int(block_errors[snr_idx]),
                           int(nb_bits[snr_idx]), int(nb_blocks[snr_idx]),
                           time.perf_counter() - start, status[snr_idx]))

            if stop_sweep:
                if verbose:
                    print(f"\nSimulation stopped at Eb/N0 = {float(ebno_dbs[snr_idx]):.1f} dB "
                          f"({status[snr_idx].name}).\n")
                break

    except KeyboardInterrupt:
        if forward_keyboard_interrupt:
            raise
        status[snr_idx] = SimStatus.INTERRUPTED
        print(f"\nSimulation stopped by the user at Eb/N0 = {float(ebno_dbs[snr_idx]):.1f} dB.")

    with np.errstate(invalid="ignore", divide="ignore"):
        ber = np.nan_to_num(bit_errors / nb_bits, nan=0.0, posinf=0.0)
        bler = np.nan_to_num(block_errors / nb_blocks, nan=0.0, posinf=0.0)
    rates = torch.from_numpy(ber).to(ebno_dbs), torch.from_numpy(bler).to(ebno_dbs)
    if not return_stats:
        return rates

    fixed_sample = (num_target_bit_errors is None and num_target_block_errors is None
                    and callback is None and SimStatus.INTERRUPTED not in status)
    stats = SimStats(*counts(), torch.from_numpy(iterations.copy()), tuple(status), fixed_sample)
    return *rates, stats
