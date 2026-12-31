"""Concurrent requests against ordinary Sionna RT-style LoS coverage."""

from concurrent.futures import CancelledError, wait
from queue import Full
from threading import Event

import pytest
import torch
from conftest import gpu

import sionna_rs.rt as rt
from sionna_rs.rt.network import engine_pool


GRID = dict(center=[0., 0., 1.5], size=[24., 16.], cell_size=[4., 4.],
            tx_batch_size=2, cell_batch_size=7)
POS = torch.tensor([[-8., 0., 6.], [8., 0., 6.], [-8., 0., 6.], [1., 0., 3.]])
POWER = torch.tensor([30., 29., 30., 27.])


def _scene():
    scene = rt.load_scene(rt.scenes.simple_street_canyon)
    scene.tx_array = rt.PlanarArray(1, 2)
    scene.set_transmitters(POS, powers_dbm=POWER, arrays=[None, rt.PlanarArray(1, 1), None, None])
    return scene


def _reference(scene, pos=POS, power=POWER):
    with scene.temporary_transmitters(positions=pos, powers_dbm=power):
        return rt.Network(scene).coverage(**GRID)


def _same(actual, expected):
    assert actual.tx_names == expected.tx_names
    for name in ("cell_ind", "rss", "interference", "sinr", "tx_positions", "cell_centers", "cell_vectors"):
        torch.testing.assert_close(getattr(actual, name).cpu(), getattr(expected, name).cpu(),
                                   rtol=2e-5, atol=1e-14)


def _hold_first(pool, monkeypatch):
    # A deterministic backlog exercises dispatch without relying on thread timing.
    entered, release = Event(), Event()
    worker = pool._workers[0]
    solve = worker.solve

    def blocked(requests):
        entered.set()
        assert release.wait(timeout=15)
        return solve(requests)

    monkeypatch.setattr(worker, "solve", blocked)
    first = pool.submit()
    assert entered.wait(timeout=15)
    return first, release


@pytest.mark.parametrize("devices", [None, pytest.param([0], marks=gpu), pytest.param([0, 1], marks=gpu)])
def test_fused_frames_with_independent_powers_and_tail_tiles(devices, monkeypatch):
    if devices and torch.cuda.device_count() < len(devices):
        pytest.skip("needs two CUDA devices")
    scene = _scene()
    inputs = [(POS + i, POWER.clone()) for i in range(5)]
    inputs[0][1].fill_(-torch.inf)
    inputs[1][1][0] = -torch.inf
    inputs[2][1][2] = -torch.inf
    refs = [_reference(scene, *pair) for pair in inputs]
    with rt.EnginePool(scene, **GRID, devices=devices, devices_per_worker=len(devices or [0]),
                       max_batch_size=3) as pool:
        first, release = _hold_first(pool, monkeypatch)
        try:
            futures = [pool.submit(pos, powers_dbm=power) for pos, power in inputs]
            for pos, power in inputs:
                pos.zero_()
                power.zero_()
        finally:
            release.set()
    assert pool.completed == (6,) and pool.batches == (3,)
    _same(first.result(), _reference(scene))
    for future, expected in zip(futures, refs, strict=True):
        _same(future.result(), expected)


def test_backpressure_cancel_and_close(monkeypatch):
    with rt.EnginePool(_scene(), **GRID, max_pending=1) as pool:
        running, release = _hold_first(pool, monkeypatch)
        try:
            assert not running.cancel()
            queued = pool.submit()
            with pytest.raises(Full):
                pool.submit()
            assert queued.cancel()
            last = pool.submit()
            assert wait([queued], timeout=1).done == {queued}
        finally:
            release.set()
    with pytest.raises(CancelledError):
        queued.result()
    _same(last.result(), running.result())
    assert pool.completed == (2,)
    pool.close()
    with pytest.raises(RuntimeError, match="closed"):
        pool.submit()


@pytest.mark.parametrize("devices", [None, pytest.param([0], marks=gpu)])
def test_inference_mode_does_not_leak_into_worker_buffers(devices):
    with torch.inference_mode():
        scene = _scene()
        with rt.EnginePool(scene, **GRID, devices=devices) as pool:
            result = pool.submit(POS + 1).result(timeout=10)
    _same(result, _reference(_scene(), POS + 1))


def test_worker_exception_and_ordered_iteration(monkeypatch):
    scene = _scene()
    with rt.EnginePool(scene, **GRID, max_pending=3, max_batch_size=2) as pool:
        worker = pool._workers[0]
        with monkeypatch.context() as patch:
            def fail(requests):
                raise RuntimeError("trace failed")

            patch.setattr(worker, "solve", fail)
            with pytest.raises(RuntimeError, match="trace failed"):
                pool.submit().result(timeout=10)
        with pytest.raises(ValueError, match="positions"):
            pool.submit(POS[:2])
        with pytest.raises(ValueError, match="powers_dbm"):
            pool.submit(powers_dbm=float("nan"))
        frames = torch.stack([POS + i * .125 for i in range(9)])
        powers = torch.stack([POWER + i for i in range(9)])
        results = list(pool.simulate(frames, powers_dbm=powers))
        assert pool.completed == (9,)
    for i, actual in enumerate(results):
        _same(actual, _reference(scene, frames[i], powers[i]))


@pytest.mark.parametrize("cuda", [False, pytest.param(True, marks=gpu)])
def test_idle_group_keeps_working_when_first_group_is_busy(monkeypatch, cuda):
    if cuda and torch.cuda.device_count() < 2:
        pytest.skip("needs two CUDA devices")
    if not cuda:
        monkeypatch.setattr(engine_pool, "_devices", lambda *a, **k: (torch.device("cpu"),) * 2)
    scene = _scene()
    with rt.EnginePool(scene, **GRID, devices=[0, 1]) as pool:
        first, release = _hold_first(pool, monkeypatch)
        try:
            for i in range(3):
                result = pool.submit(POS + i).result(timeout=10)
                _same(result, _reference(scene, POS + i))
            assert pool.completed == (0, 3)
        finally:
            release.set()
    _same(first.result(), _reference(scene))
    assert pool.completed == (1, 3)


@pytest.mark.parametrize("options", [dict(devices_per_worker=2), dict(max_pending=0), dict(max_batch_size=True),
                                     dict(distributed=True), dict(max_batch_size=4, memory_budget="1KiB")])
def test_invalid_pool_options(options):
    with pytest.raises(ValueError):
        rt.EnginePool(_scene(), **GRID, **options)
