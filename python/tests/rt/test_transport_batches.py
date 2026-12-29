"""Batched Jones evaluation against independent Sionna RT material calls."""

import pytest
import torch
from conftest import gpu

import sionna_rs.rt as rt
from sionna_rs.rt.radio_map_solvers.diffuse import scatter
from sionna_rs.rt.radio_map_solvers.material_groups import material_groups


def test_sparse_object_ids_group_by_identity_without_merging_fitted_materials():
    a, b = rt.RadioMaterial("a"), rt.RadioMaterial("b")
    ids = torch.tensor([21, 8, 90000000, 21, 10])
    groups = material_groups({21: a, 8: b, 90000000: a, 10: None}, ids)
    assert {id(mat): rows.tolist() for mat, rows in groups} == {
        id(a): [0, 2, 3], id(b): [1], id(None): [4],
    }
    assert material_groups({21: a, 8: a}, ids[:2]) == [(a, slice(None))]


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_shared_slab_matches_individual_polarization_calls(device):
    wall = rt.RadioMaterial("wall", thickness=.02, relative_permittivity=4., conductivity=.1,
                            scattering_coefficient=.55, device=device)
    normal = torch.tensor([[0., 0., 1.], [1., 0., 0.]], device=device)
    incident = torch.tensor([[.6, 0., -.8], [-.8, .6, 0.]], device=device)
    field = torch.arange(16, device=device, dtype=normal.dtype).reshape(2, 4, 2)
    actual = scatter(wall, field, incident, normal, normal, .05, 3.5e9)
    for p, vector in enumerate(field.unbind(-1)):
        jones = wall.eval_diffuse(incident, normal, normal, vector, .05, frequency=3.5e9)
        torch.testing.assert_close(actual[..., p], (jones @ vector[..., None]).squeeze(-1))
