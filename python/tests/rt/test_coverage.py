"""Check streaming coverage against an explicit sum over non-serving TX rows."""

from datetime import timedelta
from pathlib import Path
import socket
import sys

import pytest
import torch
import torch.distributed as dist
from conftest import gpu

import sionna_rs.rt as rt
from sionna_rs.rt.radio_map_solvers.coverage import CoverageAccumulator


def _powers(device="cpu", dtype=torch.float32):
    # The four cells cover a tie, a near-far pair, no signal and a unique winner.
    return torch.tensor([
        [4., 1e-12, 0., 2.],
        [1., 1e-11, 0., 2.],
        [4., 1e10, 0., 3.],
        [2., 1e-13, 0., 6.],
        [4., 1e-12, 0., 1.],
    ], dtype=dtype, device=device)


def _reference(rss, noise=1e-14):
    best, row = rss.max(dim=0)
    mask = torch.arange(len(rss), device=rss.device)[:, None] == row
    other = rss.masked_fill(mask, 0.).sum(dim=0)
    return torch.where(best > 0, row, -1).int(), best, other, best / (other + noise)


def _accumulate(rss, batches):
    acc = CoverageAccumulator(rss.shape[1], dtype=rss.dtype, device=rss.device)
    for rows in batches:
        indices = torch.tensor(rows, dtype=torch.int64, device=rss.device)
        acc.add(rss[indices], indices)
    return acc


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
@pytest.mark.parametrize("batches", [[[4, 3, 2, 1, 0]], [[3], [4, 2], [0, 1]], [[0, 1, 2], [], [4], [3]]])
def test_streaming_coverage(device, batches):
    rss = _powers(device)
    result = _accumulate(rss, batches).finish(1e-14)
    torch.testing.assert_close(result, _reference(rss), rtol=1e-6, atol=0.)


def test_local_coverage_gradients():
    rss = _powers(dtype=torch.float64).requires_grad_()
    actual = _accumulate(rss, [[4, 1, 0], [3], [2]]).finish(1e-14)
    expected = _reference(rss)
    for i in (1, 2, 3):
        grad, = torch.autograd.grad(actual[i].sum(), rss, retain_graph=True)
        reference, = torch.autograd.grad(expected[i].sum(), rss, retain_graph=True)
        torch.testing.assert_close(grad, reference)


def test_empty_coverage():
    acc = _accumulate(_powers(), [])
    idx, *powers = acc.finish(0.)
    assert (idx == -1).all()
    assert all(torch.equal(x, torch.zeros_like(x)) for x in powers)


def test_merge_shards_preserves_global_ties_and_weak_interference():
    rss = _powers()
    acc = _accumulate(rss, [])
    for rows in ([2, 4], [], [1, 3], [0]):
        partial = _accumulate(rss, [rows] if rows else [])
        before = tuple(t.clone() for t in partial.finish(1e-14))
        acc.merge_shard(partial)
        torch.testing.assert_close(partial.finish(1e-14), before)
    torch.testing.assert_close(acc.finish(1e-14), _reference(rss), rtol=1e-6, atol=0.)


def _gloo_worker(rank, url, rt_path):
    assert rt.__file__ == rt_path
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=url, rank=rank, world_size=2, timeout=timedelta(seconds=30))
    try:
        rss = _powers()
        for shards in (([[2, 4], [3]], [[1, 0]]), ([], [[4, 1, 2, 3, 0]])):
            acc = _accumulate(rss, shards[rank])
            local = tuple(t.clone() for t in acc.finish(1e-14))
            result = acc.finish(1e-14, distributed=True)
            torch.testing.assert_close(result, _reference(rss), rtol=1e-6, atol=0.)
            torch.testing.assert_close(acc.finish(1e-14), local)

        # Exercise the actual solver, with uneven shards and interleaved arrays.
        scene = rt.load_scene(rt.scenes.simple_street_canyon)
        scene.tx_array = rt.PlanarArray(1, 1)
        pair = rt.PlanarArray(1, 2)
        scene.set_transmitters(
            [[-20., 0., 8.], [20., 0., 8.], [0., 0., 10.]],
            arrays=[pair, None, pair], powers_dbm=[30., 32., 28.],
        )
        solver = rt.RadioMapSolver()
        options = dict(
            center=[0., 0., 1.5], size=[64., 32.], cell_size=[2., 2.], max_depth=0,
            precoding_vec={"tx1": torch.ones(1), "tx0": torch.ones(2), "tx2": torch.tensor([1., 1j])},
        )
        expected = _reference(solver(scene, **options).rss.flatten(1), scene.thermal_noise_power)
        summary = solver(scene, **options, distributed=True, output="coverage",
                         tx_batch_size=1, cell_batch_size=43)
        actual = (summary.cell_ind, summary.rss, summary.interference, summary.sinr)
        for value, reference in zip(actual, expected, strict=True):
            torch.testing.assert_close(value.flatten(), reference, rtol=1e-5, atol=1e-14)
        grid = {k: v for k, v in options.items() if k != "max_depth"}
        with rt.Engine(scene, **grid, distributed=True) as engine:
            resident = engine.solve()
            for name in ("cell_ind", "rss", "interference", "sinr"):
                torch.testing.assert_close(getattr(resident, name), getattr(summary, name))
        # An empty rank still participates in every reduction.
        scene.set_transmitters([[0., 0., 8.]])
        del grid["precoding_vec"]
        with rt.Engine(scene, **grid, distributed=True) as engine:
            torch.testing.assert_close(engine.solve().rss, solver(scene, **grid, max_depth=0).rss[0])
        # Finish the checks on both ranks before either tears down Gloo.
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="needs Gloo")
def test_distributed_coverage(tmp_path, monkeypatch):
    # Use a file rendezvous and local sockets only, including on offline CI workers.
    try:
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
    except PermissionError:
        pytest.skip("Gloo needs permission to open a loopback socket")
    if sys.platform in ("linux", "darwin"):
        monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo" if sys.platform == "linux" else "lo0")
    # Limit the worker thread pools before torch is imported in each child.
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    monkeypatch.setenv("MKL_NUM_THREADS", "1")
    # Make the test importable under pytest's importlib mode. Keep the
    # installed wheel ahead of the source tree, which may lack _native.
    monkeypatch.setattr(sys, "path", [*sys.path, str(Path(__file__).resolve().parents[2])])
    url = (tmp_path / "gloo").as_uri()
    torch.multiprocessing.spawn(_gloo_worker, args=(url, rt.__file__), nprocs=2)
