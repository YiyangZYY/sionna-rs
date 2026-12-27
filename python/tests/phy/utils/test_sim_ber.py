"""Tests for the Monte-Carlo sweep `phy/utils/sim_ber`.

It draws random numbers, so it is tested by its behaviour: the rates it reports,
when it stops, and what it does with a callback or bad arguments.
"""

import math

import pytest
import torch

from conftest import gpu
from sionna_rs.phy.utils import SimStats, SimStatus, sim_ber

BLOCK_LEN = 16


def flipper(p_of_ebno, record=None):
    """An `mc_fun` whose bit error probability is `p_of_ebno(ebno_db)`."""
    g = torch.Generator().manual_seed(1234)

    def mc_fun(batch_size, ebno_db):
        if record is not None:
            record.append(float(ebno_db))
        b = torch.randint(0, 2, (batch_size, BLOCK_LEN), generator=g).double()
        flips = (torch.rand(b.shape, generator=g) < p_of_ebno(float(ebno_db))).double()
        return b, (b + flips) % 2

    return mc_fun


def test_reported_rates_match_the_true_error_probability():
    p = 0.1
    ber, bler = sim_ber(flipper(lambda _: p), [0.0], 4096, 4, verbose=False)
    assert abs(float(ber[0]) - p) < 0.01
    # A block is wrong unless all of its bits survive.
    assert abs(float(bler[0]) - (1 - (1 - p) ** BLOCK_LEN)) < 0.02


def test_an_error_free_point_ends_the_sweep_and_leaves_later_points_at_zero():
    seen = []
    ber, bler = sim_ber(flipper(lambda e: 0.2 if e < 5 else 0.0, seen),
                        [0.0, 10.0, 20.0], 64, 3, verbose=False)
    assert float(ber[0]) > 0 and float(ber[1]) == 0.0
    assert float(ber[2]) == 0.0 and float(bler[2]) == 0.0  # never reached
    assert 20.0 not in seen


def test_early_stop_can_be_switched_off():
    seen = []
    sim_ber(flipper(lambda e: 0.2 if e < 5 else 0.0, seen),
            [0.0, 10.0, 20.0], 64, 2, early_stop=False, verbose=False)
    assert 20.0 in seen


def test_target_errors_stop_a_point_early():
    # At a 50% error rate every block fails, so one batch of 64 passes 50 errors.
    seen = []
    sim_ber(flipper(lambda _: 0.5, seen), [0.0], 64, 10,
            num_target_block_errors=50, verbose=False)
    assert len(seen) == 1

    seen.clear()
    sim_ber(flipper(lambda _: 0.5, seen), [0.0], 64, 10,
            num_target_bit_errors=10**9, verbose=False)
    assert len(seen) == 10  # unreachable target, so it runs every iteration


def test_target_ber_and_bler_end_the_sweep():
    ber, _ = sim_ber(flipper(lambda e: 0.4 if e < 5 else 1e-4), [0.0, 10.0, 20.0],
                     2048, 2, target_ber=1e-2, verbose=False)
    assert float(ber[1]) < 1e-2 and float(ber[2]) == 0.0

    _, bler = sim_ber(flipper(lambda e: 0.4 if e < 5 else 1e-5), [0.0, 10.0, 20.0],
                      2048, 2, target_bler=1e-2, verbose=False)
    assert float(bler[1]) < 1e-2 and float(bler[2]) == 0.0


@pytest.mark.parametrize("targets,reason", [
    ({"num_target_bit_errors": 3, "target_ber": 0.125}, SimStatus.REACHED_TARGET_BER),
    ({"num_target_block_errors": 1, "target_bler": 0.25}, SimStatus.REACHED_TARGET_BLER),
])
def test_rate_target_stops_sweep_even_when_count_target_ends_point(targets, reason):
    def trial(batch_size, ebno_db):
        bits = torch.zeros(batch_size, 4)
        estimate = bits.clone()
        estimate[0, :3] = 1
        return bits, estimate

    ber, bler, stats = sim_ber(trial, [0, 1], 8, 10, **targets, verbose=False, return_stats=True)
    assert ber.tolist() == [3 / 32, 0]
    assert bler.tolist() == [1 / 8, 0]
    assert stats.iterations.tolist() == [1, 0]
    assert stats.status == (reason, SimStatus.NOT_RUN)


def test_soft_estimates_are_hard_decided():
    g = torch.Generator().manual_seed(5)

    def mc_fun(batch_size, ebno_db):
        b = torch.randint(0, 2, (batch_size, BLOCK_LEN), generator=g).double()
        return b, (2 * b - 1) * 3.0  # confident, correct LLRs

    ber, _ = sim_ber(mc_fun, [0.0], 32, 1, soft_estimates=True, verbose=False)
    assert float(ber[0]) == 0.0
    # Without the hard decision the LLRs differ from the bits everywhere.
    ber, _ = sim_ber(mc_fun, [0.0], 32, 1, soft_estimates=False, verbose=False)
    assert float(ber[0]) == 1.0


def test_a_callback_can_move_on_or_stop():
    seen = []
    sim_ber(flipper(lambda _: 0.5, seen), [0.0, 1.0], 32, 5, verbose=False,
            callback=lambda *_: "next")
    assert seen == [0.0, 1.0]  # one iteration per point

    seen.clear()
    sim_ber(flipper(lambda _: 0.5, seen), [0.0, 1.0], 32, 5, verbose=False,
            callback=lambda *_: "stop")
    assert seen == [0.0]

    counts = []
    sim_ber(flipper(lambda _: 0.5), [0.0], 32, 3, verbose=False,
            callback=lambda i, j, e, be, ble, nb, nbl: counts.append((i, int(be))))
    assert [i for i, _ in counts] == [0, 1, 2]
    assert counts[0][1] < counts[-1][1]  # errors accumulate across iterations


def test_the_progress_table_is_printed_only_when_asked(capsys):
    sim_ber(flipper(lambda _: 0.1), [0.0, 1.0], 32, 1, verbose=False)
    assert capsys.readouterr().out == ""

    sim_ber(flipper(lambda _: 0.1), [0.0, 1.0], 32, 1, verbose=True)
    out = capsys.readouterr().out
    assert "EbNo [dB]" in out and SimStatus.REACHED_MAX_ITER.name in out
    assert out.count("EbNo [dB]") == 1  # header once, not per point


def test_sim_ber_checks_its_arguments():
    mc_fun = flipper(lambda _: 0.1)
    with pytest.raises(TypeError, match="return_stats"):
        sim_ber(mc_fun, [0.0], 8, 1, return_stats="false")
    with pytest.raises(ValueError, match="one-dimensional"):
        sim_ber(mc_fun, torch.zeros(2, 2), 8, 1)
    with pytest.raises(ValueError, match="batch_size"):
        sim_ber(mc_fun, [0.0], 0, 1, verbose=False)
    with pytest.raises(ValueError, match="max_mc_iter"):
        sim_ber(mc_fun, [0.0], 8, 0, verbose=False)
    with pytest.raises(TypeError, match="two tensors"):
        sim_ber(lambda batch_size, ebno_db: (1, 2), [0.0], 8, 1, verbose=False)
    with pytest.raises(ValueError, match="same shape"):
        sim_ber(lambda batch_size, ebno_db: (torch.zeros(8, 4), torch.zeros(8, 5)),
                [0.0], 8, 1, verbose=False)


def test_ebno_points_accept_lists_arrays_and_tensors():
    mc_fun = flipper(lambda _: 0.1)
    out = [sim_ber(mc_fun, pts, 32, 1, early_stop=False, verbose=False)[0]
           for pts in ([0.0, 1.0], torch.tensor([0.0, 1.0]), [0, 1],
                       torch.tensor([0.0, 1.0], dtype=torch.bfloat16))]
    assert all(t.shape == (2,) and t.dtype == torch.float64 for t in out)
    assert all(math.isfinite(v) for t in out for v in t.tolist())


def test_stats_distinguish_zero_errors_from_skipped_points():
    def trial(batch_size, ebno_db):
        bits = torch.zeros(batch_size, 2, 4)
        estimate = bits.clone()
        if ebno_db == 0:
            estimate[:, 0, :2] = 1
        return bits, estimate

    ber, bler, stats = sim_ber(trial, [0, 1, 2], 3, 2, verbose=False, return_stats=True)
    assert isinstance(stats, SimStats)
    assert stats.status == (SimStatus.REACHED_MAX_ITER, SimStatus.NO_ERRORS, SimStatus.NOT_RUN)
    assert stats.iterations.tolist() == [2, 2, 0]
    assert stats.bit_errors.tolist() == [12, 0, 0]
    assert stats.nb_bits.tolist() == [48, 48, 0]
    assert stats.block_errors.tolist() == [6, 0, 0]
    assert stats.nb_blocks.tolist() == [12, 12, 0]
    assert ber.tolist() == [0.25, 0, 0]
    assert bler.tolist() == [0.5, 0, 0]
    low, high = stats.bler_interval()
    assert low[1] == 0 and high[1].item() == pytest.approx(1 - 0.025 ** (1 / 12))
    assert torch.isnan(low[2]) and torch.isnan(high[2])


def test_bler_intervals_match_exact_binomial_limits():
    from scipy.stats import binomtest

    def trial(batch_size, ebno_db):
        bits = torch.zeros(batch_size, 4)
        estimate = bits.clone()
        estimate[:int(ebno_db), 0] = 1
        return bits, estimate

    _, _, stats = sim_ber(trial, [0, 1, 5, 10], 10, 1, dtype=torch.float32,
                          early_stop=False, verbose=False, return_stats=True)
    low, high = stats.bler_interval(0.9)
    assert low.dtype == high.dtype == torch.float64
    for i, errors in enumerate([0, 1, 5, 10]):
        ci = binomtest(errors, 10).proportion_ci(0.9, method="exact")
        assert low[i].item() == pytest.approx(ci.low)
        assert high[i].item() == pytest.approx(ci.high)
    for invalid in [0, 1, -0.5, 1.5, float("nan")]:
        with pytest.raises(ValueError, match="confidence_level"):
            stats.bler_interval(invalid)


@pytest.mark.parametrize("target,status", [
    ({"num_target_bit_errors": 10}, SimStatus.REACHED_TARGET_BIT_ERRORS),
    ({"num_target_block_errors": 5}, SimStatus.REACHED_TARGET_BLOCK_ERRORS),
    ({"num_target_block_errors": 10**6}, SimStatus.REACHED_MAX_ITER),
])
def test_error_targets_disable_fixed_sample_intervals(target, status):
    _, _, stats = sim_ber(flipper(lambda _: 1), [0], 8, 4, **target,
                          verbose=False, return_stats=True)
    assert stats.status == (status,)
    assert stats.iterations.item() == (4 if status == SimStatus.REACHED_MAX_ITER else 1)
    with pytest.raises(ValueError, match="fixed sample"):
        stats.bler_interval()


def test_callback_status_and_counts_do_not_alias_callback_buffers():
    def callback(i, j, ebno_dbs, bit_errors, *_):
        bit_errors.zero_()
        return "next" if j == 0 else "stop"

    _, _, stats = sim_ber(flipper(lambda _: 1), [0, 1, 2], 8, 4, verbose=False,
                          callback=callback, return_stats=True)
    assert stats.status == (SimStatus.NEXT_BY_CALLBACK, SimStatus.STOPPED_BY_CALLBACK, SimStatus.NOT_RUN)
    assert stats.bit_errors.tolist() == [8 * BLOCK_LEN, 8 * BLOCK_LEN, 0]
    with pytest.raises(ValueError, match="fixed sample"):
        stats.bler_interval()


def test_interrupted_sweep_keeps_only_completed_batches():
    seen = []

    def trial(batch_size, ebno_db):
        if seen:
            raise KeyboardInterrupt
        seen.append(ebno_db)
        bits = torch.zeros(batch_size, 4)
        return bits, 1 - bits

    _, _, stats = sim_ber(trial, [0, 1], 8, 4, verbose=False,
                          forward_keyboard_interrupt=False, return_stats=True)
    assert stats.status == (SimStatus.INTERRUPTED, SimStatus.NOT_RUN)
    assert stats.iterations.tolist() == [1, 0]
    assert stats.nb_bits.tolist() == stats.bit_errors.tolist() == [32, 0]
    with pytest.raises(ValueError, match="fixed sample"):
        stats.bler_interval()


@gpu
def test_cuda_sweep_returns_counts_on_cpu():
    def trial(batch_size, ebno_db):
        bits = torch.zeros(batch_size, 4, device=ebno_db.device)
        return bits, 1 - bits

    ber, bler, stats = sim_ber(trial, torch.zeros(1, device="cuda"), 8, 2,
                               verbose=False, return_stats=True)
    assert ber.is_cuda and bler.is_cuda
    assert stats.nb_blocks.device.type == "cpu"
    assert stats.nb_blocks.tolist() == [16]
    assert stats.bler_interval()[1].item() == 1.0
