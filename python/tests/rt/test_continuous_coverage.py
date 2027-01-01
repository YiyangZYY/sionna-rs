"""Check staggered sampled TX batches against ordinary Sionna RT-style Jones maps."""

from threading import Event

import pytest
import torch
from conftest import gpu

import sionna_rs.rt as rt
from sionna_rs.rt.network import continuous_coverage as rolling


GRID = dict(center=[0., 0., 1.5], size=[32., 16.], cell_size=[2., 2.], tx_batch_size=2,
            max_depth=2, samples_per_tx=128, diffuse_reflection=True, transmission=True)
XYZ = torch.tensor([[i * 6., 1., 6.] for i in range(-3, 4)])
POWER = torch.tensor([31., 30., 26., -torch.inf, 21., 29., 34.])


def _scene(device="cpu"):
    scene = rt.load_scene(rt.scenes.simple_street_canyon, device=device)
    scene.tx_array = rt.PlanarArray(1, 2, polarization="VH", device=device)
    for mat in scene.radio_materials.values():
        mat.scattering_coefficient = .35
    scene.set_transmitters(XYZ, powers_dbm=POWER)
    return scene


def _compare(scene, result, i):
    with scene.temporary_transmitters(positions=XYZ + i * .125, powers_dbm=POWER + i):
        ref = rt.Network(scene).coverage(**GRID, reflection_model="jones", refraction=True)
    assert torch.equal(result.cell_ind.cpu(), ref.cell_ind.cpu())
    for name in ("tx_positions", "rss", "interference", "sinr"):
        torch.testing.assert_close(getattr(result, name).cpu(), getattr(ref, name).cpu(), rtol=2e-5, atol=1e-14)


def _stagger(pool, monkeypatch):
    trace = pool._workers[0].continuous
    advance = trace.advance
    started, release = Event(), Event()
    steps = []

    def block(frames, limit, streams):
        steps.append([f.offset for f in frames])
        started.set()
        assert release.wait(20)
        return advance(frames, limit, streams)

    monkeypatch.setattr(trace, "advance", block)
    jobs = [pool.submit()]
    assert started.wait(20)
    try:
        assert pool.submit().cancel()
        jobs.extend(pool.submit(XYZ + i * .125, powers_dbm=POWER + i) for i in range(1, 5))
    finally:
        release.set()
    return jobs, steps


@pytest.mark.parametrize("devices", [None, pytest.param([0], marks=gpu), pytest.param([0, 1], marks=gpu),
                                     pytest.param([0, 1, 2, 3], marks=gpu)])
def test_late_frames_join_before_older_work_finishes(devices, monkeypatch):
    width = len(devices or [0])
    if devices and torch.cuda.device_count() < width:
        pytest.skip("needs more CUDA devices")
    # With four GPUs use smaller tiles to keep more than one step per frame.
    grid = GRID | dict(tx_batch_size=1 if width == 4 else 2)
    with rt.EnginePool(_scene(), **grid, devices=devices, devices_per_worker=width,
                       max_batch_size=3, continuous=True, adaptive=True) as pool:
        count = pool._workers[0].continuous.steps
        jobs, steps = _stagger(pool, monkeypatch)
    assert steps[:2] == [[0], [1, 0, 0]]
    history = pool.stats["default"][0]
    assert history.completed == 5 and history.peak_active == 3
    assert history.frame_steps == count * 5 and history.steps == len(steps)
    assert history.step_ms > 0 and history.oom_retries == 0
    scene = _scene("cuda:0" if devices else "cpu")
    for i, job in enumerate(jobs):
        _compare(scene, job.result(), i)


def test_oom_split_does_not_repeat_reductions(monkeypatch):
    original = rolling._joined_gain

    def reject_multiple(shard, array, rows):
        if len(rows) > 1:
            raise torch.cuda.OutOfMemoryError("simulated allocation failure")
        return original(shard, array, rows)

    monkeypatch.setattr(rolling, "_joined_gain", reject_multiple)
    scene = _scene()
    with rt.EnginePool(scene, **GRID, max_batch_size=3, continuous=True) as pool:
        jobs, _ = _stagger(pool, monkeypatch)
    stats = pool.stats["default"][0]
    assert stats.oom_retries == 2 and stats.limited_steps > 0
    for i, job in enumerate(jobs):
        _compare(scene, job.result(), i)


def test_single_frame_failure_and_recovery(monkeypatch):
    scene = _scene()
    with rt.EnginePool(scene, **GRID, max_batch_size=3, continuous=True) as pool:
        with monkeypatch.context() as patch:
            def fail(*args):
                raise torch.cuda.OutOfMemoryError("cannot fit")

            patch.setattr(rolling, "_joined_gain", fail)
            with pytest.raises(torch.cuda.OutOfMemoryError):
                pool.submit().result(10)
        _compare(scene, pool.submit().result(10), 0)
    assert pool.completed == (1,)


def test_slot_budget_and_profile_isolation():
    scene = _scene()
    with rt.EnginePool(scene, **GRID, continuous=True) as pool:
        size = pool.stats["default"][0].slot_bytes
    with pytest.raises(ValueError, match="memory_budget"):
        rt.EnginePool(scene, **GRID, continuous=True, memory_budget=size - 1)
    direct = dict(max_depth=0, diffuse_reflection=False, transmission=False)
    with rt.EnginePool(scene, **GRID, continuous=True, memory_budget=2 * size, max_batch_size=4,
                       profiles={"direct": direct}) as pool:
        assert pool.max_batch_size == 2
        assert pool.stats["direct"][0].capacity == 4
        jobs = [pool.submit(profile=name) for name in ("default", "direct", "default")]
    _compare(scene, jobs[0].result(), 0)
    _compare(scene, jobs[2].result(), 0)
    ref = rt.Network(scene).coverage(**(GRID | direct))
    torch.testing.assert_close(jobs[1].result().rss, ref.rss)


def test_live_memory_limit_and_recovery(monkeypatch):
    with rt.EnginePool(_scene(), **GRID, continuous=True, max_batch_size=4) as pool:
        trace = pool._workers[0].continuous
        with monkeypatch.context() as patch:
            patch.setattr(trace.engine, "devices", [torch.device("cuda:0"), torch.device("cuda:1")])
            free = [8, 3]
            patch.setattr(torch.cuda, "mem_get_info", lambda d: (free[d.index] * trace.slot_bytes, 1 << 35))
            assert trace.limit() == 2
            free[1] = 8
            assert trace.limit() == 4


def test_array_groups_with_different_offsets_and_muted_cells(monkeypatch):
    scene = _scene()
    pair = rt.PlanarArray(1, 2)
    scene.set_transmitters(XYZ, arrays=[None, pair, None, pair, None, pair, None], powers_dbm=POWER)
    with rt.EnginePool(scene, **GRID, continuous=True, max_batch_size=3) as pool:
        jobs, _ = _stagger(pool, monkeypatch)
        muted = pool.submit(powers_dbm=-torch.inf)
    for i, job in enumerate(jobs):
        _compare(scene, job.result(), i)
    assert (muted.result().cell_ind == -1).all()


def test_tune_can_probe_sampled_capacity():
    scene = _scene()
    options = GRID | dict(samples_per_tx=32, max_depth=1)
    with rt.EnginePool.tune(scene, **options, devices=None, continuous=True,
                            max_batch_size=2, concurrency=2, repeats=1) as pool:
        assert [trial.max_batch_size for trial in pool.tuning] == [1, 2]
        assert pool.completed == (0,)
