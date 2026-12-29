"""Sparse link selection against dense paths and Sionna RT 2.2.1 vectors."""

import pytest
import torch
from conftest import gpu, load

import sionna_rs.rt as rt
from sionna_rs._ops.rt import path_solvers as ops
from sionna_rs.rt.constants import SPEED_OF_LIGHT


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_selected_street_canyon_link_matches_sionna(device):
    f = load("rt/core.npz")
    scene = rt.load_scene(rt.scenes.simple_street_canyon, device=device)
    scene.rx_array = rt.PlanarArray(1, 1, pattern="iso", polarization="V", device=device)
    scene.set_transmitters(
        [f["canyon_tx"].tolist(), [1., 2., 3.]],
        arrays=[scene.rx_array, rt.PlanarArray(1, 2, device=device)],
    )
    scene.add(rt.Receiver("rx", f["canyon_rx"].tolist(), device=device))
    key = ("tx0", "rx")
    paths = rt.PathSolver().solve_pairs(
        scene, [key], max_depth=2, samples_per_src=200_000, refraction=False,
    )[key]

    tau, order = paths.tau[paths.valid].sort()
    amp = paths.a_complex[:, 0, :, 0].abs()[paths.valid][order]
    torch.testing.assert_close(tau.cpu(), torch.tensor(f["canyon_tau"]).float(), rtol=1e-4, atol=1e-9)
    torch.testing.assert_close(amp.cpu(), torch.tensor(f["canyon_amp"]).float(), rtol=2e-2, atol=1e-7)


def test_sparse_reflections_trace_only_selected_links(monkeypatch):
    scene = rt.load_scene(rt.scenes.simple_reflector)
    scene.tx_array = scene.rx_array = rt.PlanarArray(1, 1)
    scene.set_transmitters([[-1., 0., 1.], [-.5, .1, 1.], [0., 1., 1.]])
    scene.add([rt.Receiver("r0", [1., 0., 1.]), rt.Receiver("r1", [.6, .2, 1.])])
    solver = rt.PathSolver()
    options = dict(max_depth=1, samples_per_src=2048, refraction=False)
    dense = solver(scene, **options)
    bvh, txs, rxs = scene.bvh, scene.transmitters, scene.receivers
    trace = ops.trace_paths
    groups = []

    def inspect_group(geometry, tx, rx, **kwargs):
        assert geometry is bvh
        assert scene.transmitters == txs and scene.receivers == rxs
        groups.append((len(tx), len(rx)))
        return trace(geometry, tx, rx, **kwargs)

    monkeypatch.setattr(ops, "trace_paths", inspect_group)
    pairs = [("tx0", "r1"), ("tx1", "r0"), ("tx0", "r0")]
    links = solver.solve_pairs(scene, iter(pairs), **options)
    assert list(links) == pairs
    assert groups == [(1, 2), (1, 1)]
    assert scene.bvh is bvh and scene.transmitters == txs and scene.receivers == rxs
    freqs = torch.tensor([-1e6, 0., 1e6])
    for normalize in [True, False]:
        expected = dense.cfr(freqs, normalize_delays=normalize)
        for (tx, rx), paths in links.items():
            i, j = list(rxs).index(rx), list(txs).index(tx)
            assert paths.num_tx == paths.num_rx == 1
            torch.testing.assert_close(
                paths.cfr(freqs, normalize_delays=normalize), expected[i:i+1, :, j:j+1],
            )
            torch.testing.assert_close(paths.vertices, dense.vertices[i:i+1, j:j+1])


def test_per_site_arrays_preserve_gradients():
    scene = rt.load_scene()
    scene.tx_array = scene.rx_array = rt.PlanarArray(1, 1)
    positions = torch.tensor([[0., 0., 1.], [1., 0., 1.], [2., 0., 1.]], requires_grad=True)
    scene.set_transmitters(positions, arrays=[rt.PlanarArray(1, 2), None, None])
    scene.add(rt.Receiver("r", [3., 1., 3.]))
    scene.add(rt.Receiver("s", [4., 1., 3.]))
    pairs = [("tx0", "r"), ("tx1", "r"), ("tx0", "s")]
    paths = rt.PathSolver().solve_pairs(scene, pairs, max_depth=0)
    assert [p.num_tx_ant for p in paths.values()] == [2, 1, 2]
    sum(paths[key].tau.sum() for key in pairs[:2]).backward()
    delta = positions.detach()[:2] - scene.get("r").position
    expected = torch.zeros_like(positions)
    expected[:2] = torch.nn.functional.normalize(delta) / SPEED_OF_LIGHT
    torch.testing.assert_close(positions.grad, expected, atol=1e-14, rtol=1e-5)


def test_sparse_blocked_and_empty_paths():
    scene = rt.load_scene(rt.scenes.simple_reflector)
    scene.tx_array = scene.rx_array = rt.PlanarArray(1, 1)
    scene.set_transmitters([[0., 0., 1.]])
    scene.add([rt.Receiver("below", [1., 0., -1.]), rt.Receiver("above", [1., 0., 1.])])
    pairs = [("tx0", "below"), ("tx0", "above")]
    solver = rt.PathSolver()
    links = solver.solve_pairs(scene, pairs, max_depth=0)
    assert not links[pairs[0]].cir()[0].any()
    assert links[pairs[1]].cir()[0].any()
    empty = solver.solve_pairs(scene, pairs, max_depth=0, los=False)
    assert all(link.num_paths == 0 for link in empty.values())


def test_sparse_validation_before_tracing(monkeypatch):
    scene = rt.load_scene()
    scene.tx_array = scene.rx_array = rt.PlanarArray(1, 1)
    scene.set_transmitters([[0., 0., 1.]])
    scene.add(rt.Receiver("r", [1., 1., 1.]))
    solver = rt.PathSolver()
    monkeypatch.setattr(ops, "trace_paths", lambda *a, **kw: pytest.fail("unexpected trace"))
    key = ("tx0", "r")
    assert solver.solve_pairs(scene, []) == {}
    with pytest.raises(TypeError, match="name"):
        solver.solve_pairs(scene, [key, "ab"])
    with pytest.raises(ValueError, match="Duplicate"):
        solver.solve_pairs(scene, [key, key])
    with pytest.raises(ValueError, match="Unknown transmitter"):
        solver.solve_pairs(scene, [key, ("r", "r")])
    with pytest.raises(ValueError, match="Unknown receiver"):
        solver.solve_pairs(scene, [key, ("tx0", "missing")])
    with pytest.raises(ValueError, match="requires diffraction"):
        solver.solve_pairs(scene, [key], edge_diffraction=True)
