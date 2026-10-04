"""The random sources: their values, their consistency with the mapper, and
their statistics (they cannot be compared with Sionna draw for draw)."""

import pytest
import torch
from conftest import gpu

from sionna_rs.phy.mapping import (BinarySource, Mapper, PAMSource, QAMSource, SymbolInds2Bits,
                                   SymbolSource)


def test_bits_are_fair():
    bits = BinarySource(generator=torch.Generator().manual_seed(0))([1000, 1000])
    assert bits.shape == (1000, 1000) and bits.dtype == torch.float32
    assert set(bits.unique().tolist()) == {0.0, 1.0}
    # The mean of 10^6 fair bits is 1/2 within 5 standard deviations (5e-4 each).
    assert abs(bits.mean().item() - 0.5) < 5 * 0.5 / 1000


def test_a_generator_makes_draws_repeatable():
    draw = lambda: BinarySource(generator=torch.Generator().manual_seed(7))([64])  # noqa: E731
    assert torch.equal(draw(), draw())


def test_symbols_bits_and_indices_agree():
    source = SymbolSource("qam", 4, return_indices=True, return_bits=True,
                          generator=torch.Generator().manual_seed(1))
    x, ind, bits = source([3, 50])
    assert x.shape == ind.shape == (3, 50) and bits.shape == (3, 200)
    assert ind.dtype == torch.int32
    assert torch.equal(Mapper("qam", 4)(bits), x)
    assert torch.equal(SymbolInds2Bits(4)(ind).flatten(-2), bits)


def test_every_point_is_equally_likely():
    ind = QAMSource(4, return_indices=True, generator=torch.Generator().manual_seed(2))([160000])[1]
    counts = torch.bincount(ind.long(), minlength=16).double()
    # Each count is binomial(160000, 1/16): mean 10000, sd about 97.
    assert (counts - 10000).abs().max() < 5 * 97


def test_pam_symbols_are_pam_points():
    x = PAMSource(3, generator=torch.Generator().manual_seed(3))([500])
    assert x.shape == (500,)
    points = Mapper("pam", 3).constellation()
    assert (x.unsqueeze(-1) == points).any(-1).all()


def test_shape_must_not_be_empty():
    with pytest.raises(ValueError):
        QAMSource(2)([])


@gpu
def test_sources_on_a_gpu():
    x, bits = QAMSource(6, return_bits=True, device="cuda")([4, 32])
    assert x.is_cuda and bits.is_cuda and bits.shape == (4, 192)
