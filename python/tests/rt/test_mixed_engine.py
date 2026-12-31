"""Compare resident multi-GPU transport to the Sionna RT-style Jones map solver."""

from collections import deque
from threading import Event

import pytest
import torch
from conftest import gpu

import sionna_rs.rt as rt
from sionna_rs.rt.network import engine_pool
from sionna_rs.rt.network.coverage_profiles import DispatchHistory


GRID = dict(center=[0., 0., 1.5], size=[64., 32.], cell_size=[2., 2.], tx_batch_size=2, cell_batch_size=117)
MIXED = dict(max_depth=2, samples_per_tx=256, transmission=True, diffuse_reflection=True, seed=17)
POS = torch.tensor([[i * 9., 1., 8.] for i in range(-3, 4)])


def _scene(count=7, device="cpu"):
    scene = rt.load_scene(rt.scenes.simple_street_canyon, device=device)
    scene.tx_array = rt.PlanarArray(1, 2, pattern="tr38901", polarization="VH", device=device)
    for mat in scene.radio_materials.values():
        mat.scattering_coefficient = .35
    scene.set_transmitters(POS[:count], powers_dbm=30.)
    return scene


def _reference(scene, **options):
    opts = GRID | options
    if opts.get("max_depth"):
        opts.update(reflection_model="jones", refraction=opts.get("transmission", False))
    return rt.Network(scene).coverage(**opts)


def _same(result, ref):
    assert result.tx_names == ref.tx_names
    assert torch.equal(result.cell_ind.cpu(), ref.cell_ind.cpu())
    for key in ("rss", "interference", "sinr", "tx_positions", "cell_centers"):
        torch.testing.assert_close(getattr(result, key).cpu(), getattr(ref, key).cpu(), rtol=2e-5, atol=1e-14)


@pytest.mark.parametrize("cards", [0, pytest.param(1, marks=gpu), pytest.param(2, marks=gpu),
                                   pytest.param(4, marks=gpu)])
def test_mixed_moving_transmitters(cards):
    if cards > torch.cuda.device_count():
        pytest.skip("needs more CUDA devices")
    scene = _scene()
    reference = _scene(device="cuda:0" if cards else "cpu")
    devices = list(range(cards)) or None
    power = torch.tensor([31., 29., -torch.inf, 30., 28., 30., 33.])
    with rt.Engine(scene, devices=devices, **GRID, **MIXED) as engine:
        initial = engine.solve()
        with reference.temporary_transmitters(positions=POS + .25, powers_dbm=power):
            _same(engine.solve(POS + .25, powers_dbm=power), _reference(reference, **MIXED))
        for material in scene.radio_materials.values():
            material.scattering_coefficient = 0.
        scene.bvh["tri_v0"].zero_()
        _same(engine.solve(), initial)
    _same(initial, _reference(reference, **MIXED))
    assert not torch.equal(initial.rss.cpu(), _reference(reference).rss.cpu())


@pytest.mark.parametrize("changes", [dict(transmission=False, diffuse_reflection=False),
                                     dict(specular_reflection=False, diffuse_reflection=False),
                                     dict(transmission=False), dict(los=False)])
def test_surface_branches(changes):
    scene = _scene(3)
    opts = MIXED | changes
    with rt.Engine(scene, **GRID, **opts) as engine:
        _same(engine.solve(), _reference(scene, **opts))


@pytest.mark.parametrize("devices", [None, pytest.param([0, 1], marks=gpu)])
def test_mixed_queue_shares_geometry_and_keeps_profiles_separate(devices, monkeypatch):
    if devices and torch.cuda.device_count() < len(devices):
        pytest.skip("needs two CUDA devices")
    scene, small = _scene(), _scene(2)
    fine = dict(cell_size=[1., 1.])
    profiles = dict(street=MIXED, fine=fine, small=dict(scene=small))
    with rt.EnginePool(scene, **GRID, devices=devices, devices_per_worker=len(devices or [0]),
                       profiles=profiles, max_batch_size=2) as pool:
        def snapshot(name):
            return pool._profiles[name].workers[0].engine._shards[0].scene

        assert snapshot("default") is snapshot("fine") is snapshot("street")
        assert snapshot("small") is not snapshot("default")
        with pytest.raises(ValueError, match="positions"):
            pool.submit(POS, profile="small")
        with pytest.raises(ValueError, match="profile"):
            pool.submit(profile="missing")
        entered, release = Event(), Event()
        solve = pool._workers[0].solve

        def block(requests):
            entered.set()
            assert release.wait(15)
            return solve(requests)

        monkeypatch.setattr(pool._workers[0], "solve", block)
        first = pool.submit()
        assert entered.wait(15)
        try:
            names = ["fine", "street", "small", "fine", "street"]
            jobs = [pool.submit(profile=name) for name in names]
        finally:
            release.set()
        jobs[-1].result(20)
        frames = list(pool.simulate(POS[None, :2], profile="small"))
    assert pool.completed == (7,) and pool.batches == (6,)
    assert pool.stats["street"][0].capacity == 1
    assert pool.stats["fine"][0].batch_ms > 0
    assert pool.stats["street"][0].single_ms > 0
    _same(first.result(), _reference(scene))
    ref = _scene(device="cuda:0") if devices else scene
    refs = dict(fine=_reference(scene, **fine), street=_reference(ref, **MIXED), small=_reference(small))
    for name, job in zip(names, jobs, strict=True):
        _same(job.result(), refs[name])
    _same(frames[0], refs["small"])


def test_adaptive_batch_backoff_reprobes_both_modes():
    history = DispatchHistory(4)
    assert history.next_size() == 1
    history.observe(1, 2.)
    assert history.next_size() == 4
    history.observe(4, 9.)
    for _ in range(8):
        assert history.next_size() == 1
        history.observe(1, 2.)
    for _ in range(16):
        assert history.next_size() == 4
        history.observe(4, 4.)
    assert history.next_size() == 1


def test_adaptive_routes_follow_the_selected_profile(monkeypatch):
    monkeypatch.setattr(engine_pool, "_devices", lambda *a, **k: (torch.device("cpu"),) * 2)
    with rt.EnginePool(_scene(), **GRID, adaptive=True, profiles={"fine": dict(cell_size=[1., 1.])}) as pool:
        for name, fast in (("default", 0), ("fine", 1)):
            config = pool._profiles[name]
            idle = deque([0, 1])
            config.history[fast].observe(1, 1.)
            assert config.idle_group(idle) == 1 - fast  # Try the unseen peer.
            config.history[1 - fast].observe(1, 4.)
            assert config.idle_group(deque([0, 1])) == fast
            config.routes = 15
            assert config.idle_group(deque([1 - fast, fast])) == 1 - fast


def test_adaptive_dispatches_only_full_compatible_batches(monkeypatch):
    with rt.EnginePool(_scene(), **GRID, adaptive=True, max_batch_size=3,
                       profiles={"small": dict(scene=_scene(2))}) as pool:
        entered, release = Event(), Event()
        solve = pool._workers[0].solve
        calls = []

        def block(requests):
            calls.append(len(requests))
            entered.set()
            assert release.wait(15)
            return solve(requests)

        monkeypatch.setattr(pool._workers[0], "solve", block)
        first = pool.submit()
        assert entered.wait(15)
        try:
            jobs = [pool.submit(profile=name) for name in ("default", "small", "default", "small", "default",
                                                          "default", "default")]
        finally:
            release.set()
    first.result()
    for job in jobs:
        job.result()
    assert calls == [1, 3, 1, 1]
    assert pool.stats["small"][0].batches == 2


def test_adaptive_profile_timing_is_independent():
    with rt.EnginePool(_scene(), **GRID, profiles={"short": dict(scene=_scene(2))},
                       adaptive=True, max_batch_size=2) as pool:
        for name in ("default", "short"):
            pool.submit(profile=name).result(10)
        snapshot = pool.stats
        snapshot["short"][0].completed = 99
        assert pool.stats["short"][0].completed == 1
        assert pool.stats["default"][0].single_ms > 0


@pytest.mark.parametrize("options", [dict(max_depth=-1), dict(max_depth=1, samples_per_tx=0),
                                     dict(los=False), dict(transmission=True), dict(profiles={"default": {}}),
                                     dict(profiles={"bad": dict(devices=[0])})])
def test_invalid_profile_options(options):
    with pytest.raises(ValueError):
        rt.EnginePool(_scene(), **GRID, **options)


def test_tuning_one_sampled_profile():
    scene = _scene(2)
    with pytest.raises(ValueError, match="workload"):
        rt.EnginePool.tune(scene, **GRID, profiles={"street": MIXED}, concurrency=2, devices=None)
    with rt.EnginePool.tune(scene, **GRID, **MIXED, concurrency=2, devices=None, repeats=1) as pool:
        assert pool.max_batch_size == len(pool.tuning) == 1
        _same(pool.submit().result(10), _reference(scene, **MIXED))
