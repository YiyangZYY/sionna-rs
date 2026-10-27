"""Tests for the Monte-Carlo sweep `phy/utils/sim_ber`.

It draws random numbers, so it is tested by its behaviour: the rates it reports,
when it stops, and what it does with a callback or bad arguments.
"""

import math

import pytest
import torch

from sionna_rs.phy.utils import SimStatus, sim_ber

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
           for pts in ([0.0, 1.0], torch.tensor([0.0, 1.0]), [0, 1])]
    assert all(t.shape == (2,) and t.dtype == torch.float64 for t in out)
    assert all(math.isfinite(v) for t in out for v in t.tolist())
