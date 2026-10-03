"""`Mapper` against Sionna 2.2.1."""

import pytest
import torch
from conftest import load, rel

from sionna_rs.phy.mapping import Mapper

SIONNA = load("phy/mapping/mapper.npz")


@pytest.mark.parametrize("kind,k", [("qam", 4), ("qam", 6), ("pam", 3)])
def test_matches_sionna(kind, k):
    bits = torch.from_numpy(SIONNA[f"{kind}{k}/bits"])
    x, ind = Mapper(kind, k, return_indices=True, dtype=torch.complex128)(bits)
    assert rel(x, SIONNA[f"{kind}{k}/x"]) < 1e-14
    assert torch.equal(ind, torch.from_numpy(SIONNA[f"{kind}{k}/ind"]))
    assert ind.dtype == torch.int32


def test_float_bits_and_shape():
    x = Mapper("qam", 4)(torch.ones(2, 3, 8))
    assert x.shape == (2, 3, 2)


def test_length_must_be_a_multiple():
    with pytest.raises(ValueError):
        Mapper("qam", 4)(torch.ones(7))
