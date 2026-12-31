"""Test measured device grouping and batching against ordinary planar coverage."""

from threading import Event

import pytest
import torch
from conftest import gpu

import sionna_rs.rt as rt
from sionna_rs.rt.network import coverage_tuning
from sionna_rs.rt.network.coverage_tuning import CoverageTrial, _candidates, _winner


GRID = dict(size=[24., 16.], center=[0., 0., 1.5], cell_size=[4., 4.], tx_batch_size=2, cell_batch_size=7)
POS = torch.tensor([[-8., 1., 6.], [7., -1., 8.], [3., 0., 7.]])


def _scene():
    scene = rt.load_scene(rt.scenes.simple_street_canyon)
    scene.tx_array = rt.PlanarArray(1, 2)
    scene.set_transmitters(POS, powers_dbm=30.)
    return scene


def _check(result, scene, positions):
    with scene.temporary_transmitters(positions=positions):
        ref = rt.Network(scene).coverage(**GRID)
    for field in ("cell_ind", "tx_positions", "rss", "interference", "sinr"):
        torch.testing.assert_close(getattr(result, field).cpu(), getattr(ref, field), atol=1e-14, rtol=2e-5)


def test_group_divisors_and_latency_tiebreak():
    assert list(_candidates(4, 3, 3, 4)) == [(1, 1), (1, 2), (1, 3), (2, 1), (2, 2), (2, 3)]
    assert list(_candidates(4, 8, 1, 4)) == [(1, 1), (2, 1), (4, 1)]
    trials = [CoverageTrial(1, 1, 42., 4.), CoverageTrial(2, 2, 42., 3.),
              CoverageTrial(2, 1, 40., 1.), CoverageTrial(1, 4, skipped="budget")]
    assert _winner(trials) is trials[1]


def test_calibration_holds_probe_count_fixed_for_all_group_widths(monkeypatch):
    def probe(pool, concurrency, count):
        return 100., [1.] * count

    monkeypatch.setattr(coverage_tuning, "_probe", probe)
    for width in (1, 2, 4):
        with rt.EnginePool(_scene(), **GRID) as pool:
            pool.groups = (tuple(range(width)),) * (4 // width)
            assert coverage_tuning._measure(pool, 1, 3).frames == 24


@pytest.mark.parametrize("devices", [None, pytest.param([0, 1], marks=gpu)])
def test_tuning_measures_and_reopens_a_clean_pool(devices):
    if devices and torch.cuda.device_count() < 2:
        pytest.skip("needs two CUDA devices")
    scene = _scene()
    with rt.EnginePool.tune(scene, **GRID, devices=devices, concurrency=4, repeats=2) as pool:
        assert len(pool.tuning) == (6 if devices else 3)
        best = _winner(pool.tuning)
        assert (len(pool.groups[0]), pool.max_batch_size) == (best.devices_per_worker, best.max_batch_size)
        for row in pool.tuning:
            assert row.maps_s > 0 and row.p95_ms > 0 and row.frames == 16
            assert 0 < row.batches <= row.frames
        assert sum(pool.completed) == sum(pool.batches) == 0
        positions = torch.stack([POS + i * .25 for i in range(9)])
        results = list(pool.simulate(positions))
    assert sum(pool.completed) == 9
    for result, frame in zip(results, positions, strict=True):
        _check(result, scene, frame)


def test_explicit_tile_budget_filters_candidates():
    with rt.EnginePool.tune(_scene(), **GRID, devices=None, concurrency=4, repeats=1,
                            memory_budget="16KiB") as pool:
        assert pool.max_batch_size == 1
        assert pool.tuning[0].skipped is None
        assert all("memory_budget" in row.skipped for row in pool.tuning[1:])
    with pytest.raises(ValueError, match="coverage budget"):
        rt.EnginePool.tune(_scene(), **GRID, concurrency=1, devices=None, memory_budget=1)


def test_tuning_propagates_solver_errors(monkeypatch):
    def fail(*args):
        raise ValueError("invalid beam")

    monkeypatch.setattr(coverage_tuning, "_probe", fail)
    with pytest.raises(ValueError, match="invalid beam"):
        rt.EnginePool.tune(_scene(), **GRID, concurrency=2, devices=None)


@pytest.mark.parametrize("cancel", [False, True])
def test_sparse_traffic_and_full_batches(monkeypatch, cancel):
    def measure(pool, concurrency, repeats):
        return CoverageTrial(1, pool.max_batch_size, float(pool.max_batch_size), 1.)

    monkeypatch.setattr(coverage_tuning, "_measure", measure)
    scene = _scene()
    with rt.EnginePool.tune(scene, **GRID, concurrency=4, devices=None) as pool:
        worker = pool._workers[0]
        solve = worker.solve
        entered, release = Event(), Event()
        calls = []

        def block(requests):
            calls.append(len(requests))
            entered.set()
            assert release.wait(timeout=10)
            return solve(requests)

        monkeypatch.setattr(worker, "solve", block)
        first = pool.submit()
        assert entered.wait(timeout=10)
        try:
            jobs = [pool.submit(POS + i) for i in range(6)]
            if cancel:
                for job in jobs[3:]:
                    assert job.cancel()
        finally:
            release.set()
    assert calls == ([1, 1, 1, 1] if cancel else [1, 4, 1, 1])
    _check(first.result(), scene, POS)
    for i, job in enumerate(jobs):
        if not job.cancelled():
            _check(job.result(), scene, POS + i)


@pytest.mark.parametrize("kwargs", [dict(concurrency=False), dict(concurrency=0), dict(concurrency=3, max_pending=2),
                                    dict(concurrency=1, repeats=0), dict(concurrency=2, devices_per_worker=1)])
def test_invalid_tuning_inputs(kwargs):
    with pytest.raises(ValueError):
        rt.EnginePool.tune(_scene(), **GRID, **kwargs)
