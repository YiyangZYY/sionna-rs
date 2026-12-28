"""Restart a sim_ber sweep and compare it with an uninterrupted PyTorch run.

Checkpoints extend the Monte Carlo loop in Sionna 2.2.1's phy/utils/misc.py.
Interrupt after drawing a batch to catch snapshots that advance the random
streams past the last batch included in the counts.
"""

import os

import pytest
import torch
from conftest import gpu

from sionna_rs.phy.utils import SimCheckpoint, SimStatus, sim_ber


def _assert_same_result(actual, expected):
    for a, b in zip(actual[:2], expected[:2]):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    stats, reference = actual[2], expected[2]
    assert stats.status == reference.status
    for name in ("iterations", "bit_errors", "block_errors", "nb_bits", "nb_blocks"):
        torch.testing.assert_close(getattr(stats, name), getattr(reference, name))


def _restart_random_sweep(path, device, every, interrupt_at, saved_batches):
    options = dict(ebno_dbs=[0., 1., 2.], batch_size=7, max_mc_iter=4, device=device,
                   early_stop=False, verbose=False, return_stats=True)
    streams = (torch.Generator(), torch.Generator(device=device))

    def seed_all(seed):
        torch.default_generator.manual_seed(seed)
        if device == "cuda":
            torch.cuda.manual_seed(seed + 1)
        for i, rng in enumerate(streams):
            rng.manual_seed(seed + 2 + i)

    def draw(shape):
        return (torch.rand(shape), torch.rand(shape, device=device),
                torch.rand(shape, generator=streams[0]),
                torch.rand(shape, generator=streams[1], device=device))

    def trial(batch_size, ebno_db):
        a, b, c, d = draw((batch_size, 8))
        bits = a.to(device) < b
        flips = c.to(device) < d / (2 + ebno_db)
        return bits, bits ^ flips

    calls = []

    def interrupted(batch_size, ebno_db):
        assert path.is_file()  # The initial snapshot precedes even the first draw.
        calls.append(float(ebno_db))
        result = trial(batch_size, ebno_db)
        if len(calls) == interrupt_at:
            raise KeyboardInterrupt
        return result

    with torch.random.fork_rng(devices=[torch.cuda.current_device()] if device == "cuda" else []):
        seed_all(17)
        expected = sim_ber(trial, **options)
        next_draw = draw((8,))

        seed_all(17)
        checkpoint = SimCheckpoint(path, run_id="qam-v1", every=every, generators=streams)
        with pytest.raises(KeyboardInterrupt):
            sim_ber(interrupted, checkpoint=checkpoint, **options)

        # A fresh process can start with different RNG states and new generators.
        streams = (torch.Generator(), torch.Generator(device=device))
        seed_all(31)
        checkpoint = SimCheckpoint(path, run_id="qam-v1", every=every, generators=streams, resume=True)
        resumed = sim_ber(interrupted, checkpoint=checkpoint, **options)
        assert calls[interrupt_at:] == ([0.] * 4 + [1.] * 4 + [2.] * 4)[saved_batches:]
        _assert_same_result(resumed, expected)
        for actual, reference in zip(draw((8,)), next_draw):
            assert torch.equal(actual, reference)
        for actual, reference in zip(resumed[2].bler_interval(), expected[2].bler_interval()):
            assert torch.equal(actual, reference)


@pytest.mark.parametrize("every,interrupt_at,saved_batches", [
    (1, 7, 6),   # Midway through the second point.
    (3, 1, 0),   # Replay from the initial snapshot.
    (2, 4, 2),   # One completed but unsaved batch must be replayed.
    (99, 6, 4),  # Always commit at the point boundary.
])
def test_resume_random_sweep(tmp_path, every, interrupt_at, saved_batches):
    _restart_random_sweep(tmp_path / "sweep.pt", "cpu", every, interrupt_at, saved_batches)


@gpu
def test_resume_cuda_sweep(tmp_path):
    _restart_random_sweep(tmp_path / "sweep.pt", "cuda", every=1, interrupt_at=7, saved_batches=6)


@pytest.mark.parametrize("target,reason", [
    ({"num_target_bit_errors": 9}, SimStatus.REACHED_TARGET_BIT_ERRORS),
    ({"num_target_block_errors": 5}, SimStatus.REACHED_TARGET_BLOCK_ERRORS),
])
def test_resume_preserves_error_targets_and_early_stop(tmp_path, target, reason):
    options = dict(ebno_dbs=[0., 1., 2.], batch_size=8, max_mc_iter=5, verbose=False,
                   forward_keyboard_interrupt=False, return_stats=True, **target)
    path = tmp_path / "targets.pt"
    calls = []

    def trial(batch_size, ebno_db):
        bits = torch.zeros(batch_size, 4)
        estimate = bits.clone()
        if ebno_db == 0:
            estimate[:2, :2] = 1
        return bits, estimate

    def interrupted(batch_size, ebno_db):
        calls.append(float(ebno_db))
        if len(calls) == 3:
            raise KeyboardInterrupt
        return trial(batch_size, ebno_db)

    expected = sim_ber(trial, **options)
    partial = sim_ber(interrupted, checkpoint=SimCheckpoint(path, run_id="targets", every=1), **options)
    assert partial[2].iterations.tolist() == [2, 0, 0]
    assert partial[2].status[0] == SimStatus.INTERRUPTED

    resume = SimCheckpoint(path, run_id="targets", resume=True)
    resumed = sim_ber(interrupted, checkpoint=resume, **options)
    _assert_same_result(resumed, expected)
    assert calls[3:] == [0.] + [1.] * 5
    assert resumed[2].status == (reason, SimStatus.NO_ERRORS, SimStatus.NOT_RUN)
    with pytest.raises(ValueError, match="fixed sample"):
        resumed[2].bler_interval()

    calls.clear()
    _assert_same_result(sim_ber(interrupted, checkpoint=resume, **options), expected)
    assert not calls


def test_checkpoint_rejects_overwrite_and_incompatible_settings(tmp_path):
    path = tmp_path / "settings.pt"
    options = dict(ebno_dbs=[0., 1.], batch_size=3, max_mc_iter=2, verbose=False, return_stats=True)

    def trial(batch_size, ebno_db):
        bits = torch.zeros(batch_size, 4)
        return bits, 1 - bits

    fresh = SimCheckpoint(path, run_id="qam-v1")
    expected = sim_ber(trial, checkpoint=fresh, **options)
    original = path.read_bytes()
    with pytest.raises(FileExistsError):
        sim_ber(trial, checkpoint=fresh, **options)
    for change in ({"ebno_dbs": [1., 0.]}, {"batch_size": 4}, {"max_mc_iter": 3},
                   {"num_target_bit_errors": 8}, {"target_bler": 0.1}, {"early_stop": False},
                   {"soft_estimates": True}, {"dtype": torch.float32}):
        with pytest.raises(ValueError):
            sim_ber(trial, checkpoint=SimCheckpoint(path, run_id="qam-v1", resume=True),
                    **(options | change))
    for change in ({"run_id": "qam-v2"}, {"run_id": "qam-v1", "generators": (torch.Generator(),)}):
        with pytest.raises(ValueError):
            sim_ber(trial, checkpoint=SimCheckpoint(path, resume=True, **change), **options)
    assert path.read_bytes() == original

    def already_done(**kwargs):
        pytest.fail("a completed sweep must not evaluate any further batches")

    resumed = sim_ber(already_done, checkpoint=SimCheckpoint(path, run_id="qam-v1", resume=True), **options)
    _assert_same_result(resumed, expected)


@pytest.mark.parametrize("kwargs", [
    {"run_id": " "}, {"run_id": "link", "every": 0}, {"run_id": "link", "every": -1},
    {"run_id": "link", "every": True}, {"run_id": "link", "resume": "false"},
    {"run_id": "link", "generators": (None,)},
])
def test_invalid_checkpoint_settings(tmp_path, kwargs):
    with pytest.raises(ValueError):
        SimCheckpoint(tmp_path / "invalid.pt", **kwargs)


def test_checkpoint_rejects_callbacks(tmp_path):
    checkpoint = SimCheckpoint(tmp_path / "callback.pt", run_id="qam-v1")
    with pytest.raises(ValueError):
        sim_ber(lambda **kwargs: pytest.fail("invalid sweep started"), [0.], 8, 2,
                callback=lambda *_: None, checkpoint=checkpoint)


def test_failed_replacement_preserves_last_committed_batch(tmp_path, monkeypatch):
    path = tmp_path / "sweep.npz"
    calls = []

    def trial(batch_size, ebno_db):
        calls.append(float(ebno_db))
        bits = torch.zeros(batch_size, 8)
        return bits, 1 - bits

    def fail_replace(src, dst):
        raise OSError("simulated storage failure")

    options = dict(ebno_dbs=[0.], batch_size=3, max_mc_iter=2, verbose=False, return_stats=True)
    with monkeypatch.context() as patch:
        # Fail only when publishing the second batch, leaving the first intact.
        def interrupted(batch_size, ebno_db):
            if calls:
                patch.setattr(os, "replace", fail_replace)
            return trial(batch_size, ebno_db)

        with pytest.raises(OSError, match="storage failure"):
            sim_ber(interrupted, checkpoint=SimCheckpoint(path, run_id="link", every=1), **options)
    assert list(tmp_path.iterdir()) == [path]
    calls.clear()
    _, _, stats = sim_ber(trial, checkpoint=SimCheckpoint(path, run_id="link", resume=True), **options)
    assert calls == [0.]
    assert stats.iterations.tolist() == [2]
    assert stats.bit_errors.tolist() == [48]


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_resume_coded_qam_after_incomplete_batch(tmp_path, device):
    from sionna_rs.links import CodedQAMLink

    path = tmp_path / "qam.npz"
    options = dict(ebno_dbs=[0., 4., 8.], batch_size=8, max_mc_iter=5, device=device,
                   early_stop=False, verbose=False, return_stats=True)
    link = CodedQAMLink(64, 64, fec=None, channel="rayleigh", device=device)

    def interrupt(module, inputs, outputs):
        nonlocal batches
        batches += 1
        if batches == 8:
            raise KeyboardInterrupt

    batches = 0
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(42)
        expected = sim_ber(link, **options)
        next_seed = torch.rand(4)
        torch.default_generator.manual_seed(42)
        with link.register_forward_hook(interrupt), pytest.raises(KeyboardInterrupt):
            sim_ber(link, checkpoint=SimCheckpoint(path, "experiment", every=2), **options)
        resumed = SimCheckpoint(path, "experiment", resume=True)
        with pytest.raises(ValueError, match="configuration"):
            sim_ber(CodedQAMLink(64, 64, fec=None, channel="awgn", device=device),
                    checkpoint=resumed, **options)
        actual = sim_ber(link, checkpoint=resumed, **options)
        _assert_same_result(actual, expected)
        assert torch.equal(torch.rand(4), next_seed)
