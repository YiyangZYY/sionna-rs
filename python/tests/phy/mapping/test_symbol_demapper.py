"""`SymbolDemapper` against Sionna 2.2.1."""

import pytest
import torch
from conftest import load, rel

from sionna_rs.phy.mapping import Constellation, SymbolDemapper

SIONNA = load("phy/mapping/symbol_demapper.npz")
Y, NO, PRIOR = (torch.from_numpy(SIONNA[k]) for k in ("y", "no", "prior"))
QAM16 = Constellation("custom", 4, points=torch.from_numpy(SIONNA["points"]),
                      dtype=torch.complex128)


@pytest.mark.parametrize("name", ["noprior", "prior"])
def test_matches_sionna(name):
    prior = PRIOR if name == "prior" else None
    logits = SymbolDemapper(constellation=QAM16)(Y, NO, prior)
    assert rel(logits, SIONNA[f"{name}/logits"]) < 1e-14
    hard = SymbolDemapper(constellation=QAM16, hard_out=True)(Y, NO, prior)
    assert hard.dtype == torch.int32
    assert torch.equal(hard.long(), torch.from_numpy(SIONNA[f"{name}/hard"]))


def test_probabilities_sum_to_one():
    logits = SymbolDemapper("qam", 6)(torch.randn(3, 20, dtype=torch.complex64), 0.1)
    assert torch.allclose(logits.exp().sum(-1), torch.ones(3, 20))


def test_gradients_match_finite_differences():
    d = SymbolDemapper("qam", 4, dtype=torch.complex128)
    y = torch.randn(2, 3, dtype=torch.complex128, requires_grad=True)
    no = torch.rand(2, 3, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda y, no: d(y, no + 0.1), (y, no))
