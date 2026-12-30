"""Specular reflection before and after diffraction against Sionna RT 2.2.1."""

import pytest
import torch
from conftest import gpu, load

import sionna_rs.rt as rt
from sionna_rs.rt.constants import InteractionType


def _scene(data, device):
    scene = rt.load_scene(rt.scenes.box_knife, merge_shapes=False, device=device)
    scene.frequency = 3.5e9
    scene.tx_array = scene.rx_array = rt.PlanarArray(1, 1, pattern="iso", polarization="VH", device=device)
    for i, pos in enumerate(data["tx"]):
        scene.add(rt.Transmitter(f"tx{i}", position=pos.tolist(), device=device))
    for i, pos in enumerate(data["rx"]):
        scene.add(rt.Receiver(f"rx{i}", position=pos.tolist(), device=device))
    return scene


def _match(paths, data):
    """Pair paths by link, ordered interactions and both world-space vertices."""
    spec, diff = InteractionType.SPECULAR, InteractionType.DIFFRACTION
    first, second = paths.interactions.cpu().unbind(2)
    valid = paths.valid.cpu()
    sd = valid & (first == spec) & (second == diff)
    ds = valid & (first == diff) & (second == spec)
    assert sd.any(-1).all() and ds.any(-1).all()
    assert (sd | ds).sum() == len(data["tau"])

    r = torch.from_numpy(data["receiver"])
    t = torch.from_numpy(data["transmitter"])
    events = torch.from_numpy(data["interactions"]).long()
    same = valid[r, t] & (first[r, t] == events[:, :1]) & (second[r, t] == events[:, 1:])
    vertices = paths.vertices.cpu()[r, t].transpose(1, 2)
    error = (vertices - torch.from_numpy(data["vertices"])[:, None]).abs().amax((2, 3))
    # Sionna image_method.py offsets rays at the diffraction edge by 1 mm
    # during the backward trace. The analytic mirror solve uses the exact edge.
    matches = same & (error < 1.1e-3)
    assert (matches.sum(-1) == 1).all()
    slot = matches.long().argmax(-1)
    assert len(torch.stack((r, t, slot), dim=1).unique(dim=0)) == len(slot)
    return r, t, slot


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
@torch.no_grad()
def test_reflection_and_diffraction_in_both_orders(device):
    data = load("rt/reflected_diffraction.npz")
    assert str(data["version"]) == "2.2.1"
    scene = _scene(data, device)
    paths = rt.PathSolver()(
        scene, max_depth=2, samples_per_src=4096, los=False, specular_reflection=True,
        refraction=False, diffraction=True, reflected_diffraction=True, seed=42,
    )
    r, t, slot = _match(paths, data)
    tau = paths.tau.cpu()[r, t, slot]
    torch.testing.assert_close(tau, torch.from_numpy(data["tau"]), rtol=1e-6, atol=0.)

    # Remove the carrier from each path before comparing with official paths.a.
    # The vertex offset mostly affects short wedge-to-mirror segments.
    coeff = paths.a_complex.cpu()[r, :, t, :, slot]
    field = coeff * torch.exp(2j * torch.pi * scene.frequency * tau.double())[:, None, None]
    expected = torch.from_numpy(data["a"]).to(field)
    assert field.shape == (len(tau), 2, 2)
    torch.testing.assert_close(field, expected, rtol=.01, atol=1e-10)


def test_selected_link_matches_dense_solve_and_respects_budget():
    scene = _scene(load("rt/reflected_diffraction.npz"), "cpu")
    solver = rt.PathSolver()
    options = dict(max_depth=2, samples_per_src=4096, los=False, refraction=False,
                   diffraction=True, reflected_diffraction=True)
    dense = solver(scene, **options)
    key = ("tx0", "rx1")
    selected = solver.solve_pairs(scene, [key], **options)[key]
    mask = dense.valid[1, 0]
    assert mask.sum() == selected.valid.sum()
    torch.testing.assert_close(selected.a_complex[0, :, 0, :, selected.valid[0, 0]],
                               dense.a_complex[1, :, 0, :, mask])
    limit = int(mask.sum()) - 1
    limited = solver.solve_pairs(scene, [key], max_num_paths_per_src=limit, **options)[key]
    assert limited.num_paths == limit and limited.valid.all()
    torch.testing.assert_close(limited.interactions, selected.interactions[..., :limit])
    torch.testing.assert_close(limited.vertices, selected.vertices[..., :limit, :])


@pytest.mark.parametrize("invalid", [dict(max_depth=1), dict(diffraction=False), dict(specular_reflection=False)])
def test_inconsistent_options_fail_before_tracing(invalid):
    options = dict(max_depth=2, diffraction=True, reflected_diffraction=True)
    with pytest.raises(ValueError, match="reflected_diffraction requires"):
        rt.PathSolver()(rt.Scene(), **(options | invalid))
