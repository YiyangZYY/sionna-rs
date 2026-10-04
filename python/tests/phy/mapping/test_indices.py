"""`SymbolInds2Bits`, `QAM2PAM` and `PAM2QAM` against Sionna 2.2.1."""

import pytest
import torch
from conftest import load

from sionna_rs.phy.mapping import PAM2QAM, QAM2PAM, SymbolInds2Bits

SIONNA = load("phy/mapping/indices.npz")


@pytest.mark.parametrize("k", [2, 4, 6])
def test_symbol_indices_to_bits(k):
    bits = SymbolInds2Bits(k, dtype=torch.float64)(torch.arange(2**k).reshape(2, -1))
    assert torch.equal(bits, torch.from_numpy(SIONNA[f"{k}/bits"]))


@pytest.mark.parametrize("k", [2, 4, 6])
def test_qam_to_pam_and_back(k):
    ind = torch.arange(2**k).reshape(2, -1)
    pam1, pam2 = QAM2PAM(k)(ind)
    assert torch.equal(pam1.long(), torch.from_numpy(SIONNA[f"{k}/pam1"]))
    assert torch.equal(pam2.long(), torch.from_numpy(SIONNA[f"{k}/pam2"]))
    assert torch.equal(PAM2QAM(k)(pam1, pam2), ind.to(torch.int32))

    m = 2 ** (k // 2)
    a, b = torch.meshgrid(torch.arange(m), torch.arange(m), indexing="ij")
    assert torch.equal(PAM2QAM(k)(a, b).long(), torch.from_numpy(SIONNA[f"{k}/qam"]))


@pytest.mark.parametrize("k", [2, 4])
def test_pam_logits_to_qam_logits_match_sionna(k):
    l1, l2 = (torch.from_numpy(SIONNA[f"{k}/logits{i}"]) for i in (1, 2))
    assert torch.equal(PAM2QAM(k, hard_in_out=False)(l1, l2),
                       torch.from_numpy(SIONNA[f"{k}/qam_logits"]))


@pytest.mark.parametrize("k", [2, 4, 6, 8])
def test_pam_logits_to_qam_logits_follow_the_definition(k):
    # Each QAM point's logit is the sum of the logits of its two PAM parts.
    # Sionna 2.2.1 orders the points wrongly from 64-QAM up: it gathers with
    # the QAM index table where the table's inverse is needed, and the two
    # coincide only up to 16-QAM. So 64-QAM is checked here, not against it.
    m = 2 ** (k // 2)
    l1, l2 = torch.randn(3, m, dtype=torch.float64), torch.randn(3, m, dtype=torch.float64)
    pam1, pam2 = QAM2PAM(k)(torch.arange(2**k))
    expected = l1[:, pam1.long()] + l2[:, pam2.long()]
    assert torch.equal(PAM2QAM(k, hard_in_out=False)(l1, l2), expected)


def test_qam_needs_an_even_number_of_bits():
    for make in (QAM2PAM, PAM2QAM):
        with pytest.raises(ValueError):
            make(3)
