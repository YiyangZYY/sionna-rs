"""Single-edge propagation against Sionna RT 2.2.1's PathSolver."""

from pathlib import Path

import numpy as np
import pytest
import torch
from conftest import gpu

import sionna_rs.rt as rt
from sionna_rs.rt.constants import InteractionType

GOLDEN = Path(__file__).resolve().parents[3] / "fixtures/rt/diffraction.npz"
ONLY = dict(max_depth=1, los=False, specular_reflection=False, refraction=False, diffraction=True)


def _scene(device="cpu"):
    scene = rt.load_scene(rt.scenes.simple_wedge, device=device)
    scene.tx_array = scene.rx_array = rt.PlanarArray(
        num_rows=1, num_cols=1, pattern="iso", polarization="VH", device=device,
    )
    with np.load(GOLDEN) as data:
        for i, pos in enumerate(data["tx"]):
            scene.add(rt.Transmitter(f"tx{i}", position=pos.tolist(), device=device))
        for i, pos in enumerate(data["rx"]):
            scene.add(rt.Receiver(f"rx{i}", position=pos.tolist(), device=device))
    return scene


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_dense_and_sparse_wedge_links(device):
    scene = _scene(device)
    solver = rt.PathSolver()
    paths = solver(scene, **ONLY)
    assert paths.valid.all() and (paths.interactions == int(InteractionType.DIFFRACTION)).all()
    assert (paths.objects == scene.get("wedge").object_id).all()
    with np.load(GOLDEN) as ref:
        assert ref["sionna_version"] == "2.2.1"
        np.testing.assert_allclose(paths.tau.detach().cpu(), ref["tau"], rtol=2e-6)
        np.testing.assert_allclose(paths.vertices.detach().cpu(), ref["vertices"].transpose(1, 2, 0, 3, 4),
                                   atol=2e-6)
        # With one path per link, normalized CIR removes the carrier phase.
        a = paths.cir()[0][..., 0].detach().cpu()
        np.testing.assert_allclose(a, ref["a"], rtol=2e-4, atol=2e-11)
    pairs = [("tx1", "rx2"), ("tx0", "rx0"), ("tx1", "rx0")]
    for (tx, rx), link in solver.solve_pairs(scene, pairs, **ONLY).items():
        torch.testing.assert_close(link.a_complex[0, :, 0], paths.a_complex[int(rx[-1]), :, int(tx[-1])])


def test_wedge_merge_and_link_budget():
    scene = _scene()
    options = dict(max_depth=2, samples_per_src=2048, refraction=False)
    solver = rt.PathSolver()
    base = solver(scene, **options)
    combined = solver(scene, diffraction=True, **options)
    assert torch.equal(combined.valid.sum(-1), base.valid.sum(-1) + 1)
    single = solver(scene, diffraction=True, max_num_paths_per_src=1, **options)
    assert single.num_paths == 1 and single.valid.all()
    assert torch.equal(single.interactions[..., 0], combined.interactions[..., 0])
    for r, t in base.valid.any(-1).nonzero().tolist():
        actual = combined.a_complex[r, :, t, :, :int(base.valid[r, t].sum())]
        torch.testing.assert_close(actual, base.a_complex[r, :, t, :, base.valid[r, t]])
    direct = solver(scene, diffraction=True, max_depth=0)
    assert direct.num_paths == 1 and direct.interactions.numel() == 0


def test_open_edges_require_opt_in_and_preserve_position_gradient():
    scene = _scene()
    scene.get("tx0").position.requires_grad_()
    paths = rt.PathSolver()(scene, edge_diffraction=True, **ONLY)
    assert paths.num_paths > 1
    paths.tau.sum().backward()
    gradient = scene.get("tx0").position.grad
    assert gradient.isfinite().all() and gradient.norm() > 0
