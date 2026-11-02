"""Tests for `phy/utils/tensors` against Sionna 2.2.1 (`fixtures/phy/utils/tensors.npz`)."""

import pytest
import torch
from conftest import load

from sionna_rs.phy.utils import (
    diag_part_axis,
    enumerate_indices,
    expand_to_rank,
    find_true_position,
    flatten_dims,
    flatten_last_dims,
    flatten_multi_index,
    gather_from_batched_indices,
    insert_dims,
    random_tensor_from_values,
    split_dim,
    tensor_values_are_in_set,
)


@pytest.fixture(scope="module")
def f():
    return load("phy/utils/tensors.npz")


def test_helpers_match_sionna(f):
    x, indices, mask = (torch.from_numpy(f[k]) for k in ("x", "indices", "mask"))
    results = {
        "expand_to_rank": expand_to_rank(x, 6, axis=1),
        "flatten_dims": flatten_dims(x, 2, 1),
        "flatten_last_dims": flatten_last_dims(x, 3),
        "insert_dims": insert_dims(x, 2, axis=-2),
        "split_dim": split_dim(flatten_last_dims(x, 2), [5, 4], 2),
        "diag_part_axis": diag_part_axis(x[:, :, :3, :3], axis=-2, offset=1),
        "flatten_multi_index": flatten_multi_index(indices, list(x.shape)),
        "gather_from_batched_indices": gather_from_batched_indices(x, indices),
        "enumerate_indices": enumerate_indices([2, 3, 2]),
        "find_first": find_true_position(mask, side="first", axis=1),
        "find_last": find_true_position(mask, side="last", axis=-1),
    }
    for name, value in results.items():
        expected = torch.from_numpy(f[name])
        assert value.shape == expected.shape, name
        assert torch.equal(value, expected.to(value.dtype)), name


def test_random_values_and_set_membership():
    g = torch.Generator().manual_seed(1)
    values = torch.tensor([-3, 1, 7])
    t = random_tensor_from_values(values, (1000,), dtype=torch.float32, generator=g)
    assert t.dtype == torch.float32
    assert bool(tensor_values_are_in_set(t, [-3.0, 1.0, 7.0]))
    assert not bool(tensor_values_are_in_set(t, [1.0, 7.0]))
    counts = torch.stack([(t == v).sum() for v in values.float()])
    assert int(counts.min()) > 250  # Roughly uniform.


def test_helpers_check_their_arguments():
    x = torch.zeros(2, 3)
    with pytest.raises(ValueError, match="num_dims"):
        flatten_dims(x, 1, 0)
    with pytest.raises(ValueError, match="axis"):
        insert_dims(x, 1, axis=4)
    with pytest.raises(ValueError, match="out of bounds"):
        flatten_multi_index(torch.tensor([[2, 0]]), [2, 3])
    with pytest.raises(ValueError, match="side"):
        find_true_position(x > 0, side="middle")
