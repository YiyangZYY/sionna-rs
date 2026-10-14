"""`KroneckerModel` and `PerColumnModel` against Sionna 2.2.1."""

import numpy as np
import pytest
import torch
from conftest import load, rel

from sionna_rs.phy.channel import KroneckerModel, PerColumnModel

REF = load("phy/channel/spatial_correlation.npz")
H = torch.from_numpy(REF["h"])
R_TX, R_RX, R_COLS = (torch.from_numpy(REF[name]) for name in ("r_tx", "r_rx", "r_cols"))


def test_kronecker_matches_sionna():
    assert rel(KroneckerModel(R_TX, R_RX)(H), REF["kronecker"]) < 1e-12
    assert rel(KroneckerModel(r_tx=R_TX)(H), REF["kronecker_tx_only"]) < 1e-12


def test_per_column_matches_sionna():
    assert rel(PerColumnModel(R_COLS)(H), REF["per_column"]) < 1e-12


def test_no_correlation_leaves_h_alone():
    assert torch.equal(KroneckerModel()(H), H)
    assert torch.equal(PerColumnModel()(H), H)


def test_single_precision_follows_h():
    out = KroneckerModel(R_TX, R_RX)(H.to(torch.complex64))
    assert out.dtype == torch.complex64
    assert rel(out, REF["kronecker"]) < 1e-5


def test_a_correlation_that_is_not_positive_definite_is_refused():
    with pytest.raises(torch.linalg.LinAlgError):
        KroneckerModel(r_rx=torch.ones(8, 8, dtype=torch.complex128))(H)


def test_kronecker_gives_the_covariance_it_promises():
    # vec(R_rx^1/2 H R_tx^1/2) (columns stacked) has covariance R_tx^T kron R_rx.
    g = torch.Generator().manual_seed(1)
    n = 200_000
    h = torch.randn(n, *H.shape[1:], dtype=torch.complex128, generator=g)
    v = KroneckerModel(R_TX, R_RX)(h).mT.reshape(n, -1)
    cov = (v.mT @ v.conj()) / n
    expected = np.kron(REF["r_tx"].T, REF["r_rx"])
    assert np.abs(cov.numpy() - expected).max() < 0.03
