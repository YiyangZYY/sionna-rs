"""`SymbolLogits2LLRs`, `LLRs2SymbolLogits` and `SymbolLogits2Moments`
against Sionna 2.2.1."""

import pytest
import torch
from conftest import load, rel

from sionna_rs.phy.mapping import LLRs2SymbolLogits, SymbolLogits2LLRs, SymbolLogits2Moments

SIONNA = load("phy/mapping/logits.npz")
Z, PRIOR = torch.from_numpy(SIONNA["z"]), torch.from_numpy(SIONNA["prior"])


@pytest.mark.parametrize("method", ["app", "maxlog"])
@pytest.mark.parametrize("prior", ["noprior", "prior", "bitprior"])
def test_logits_to_llrs(method, prior):
    p = {"noprior": None, "prior": PRIOR, "bitprior": PRIOR[0, 0]}[prior]
    llr = SymbolLogits2LLRs(method, 4)(Z, p)
    assert rel(llr, SIONNA[f"{method}/{prior}/llr"]) < 1e-14


@pytest.mark.parametrize("method", ["app", "maxlog"])
def test_logits_to_hard_bits(method):
    hard = SymbolLogits2LLRs(method, 4, hard_out=True)(Z, PRIOR)
    assert torch.equal(hard, torch.from_numpy(SIONNA[f"{method}/hard"]))


def test_llrs_to_logits():
    llr = torch.from_numpy(SIONNA["to_logits/llr"])
    assert rel(LLRs2SymbolLogits(4)(llr), SIONNA["to_logits/logits"]) < 1e-14
    hard = LLRs2SymbolLogits(4, hard_out=True)(llr)
    assert hard.dtype == torch.int32
    assert torch.equal(hard.long(), torch.from_numpy(SIONNA["to_logits/hard"]))


def test_moments():
    mean, var = SymbolLogits2Moments("qam", 4, dtype=torch.complex128)(Z)
    assert rel(mean, SIONNA["moments/mean"]) < 1e-14
    assert rel(var, SIONNA["moments/var"]) < 1e-14


def test_llrs_survive_a_round_trip():
    # Bit LLRs to point logits and back give the same LLRs: independent bits
    # are exactly what a product of per-bit probabilities describes.
    llr = 3 * torch.randn(5, 7, 4, dtype=torch.float64)
    back = SymbolLogits2LLRs("app", 4)(LLRs2SymbolLogits(4)(llr))
    assert rel(back, llr) < 1e-12


def test_unknown_method_is_refused():
    with pytest.raises(ValueError):
        SymbolLogits2LLRs("exact", 4)
