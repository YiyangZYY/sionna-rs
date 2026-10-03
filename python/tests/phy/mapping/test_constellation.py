"""`qam`, `pam` and `Constellation` against Sionna 2.2.1."""

import pytest
import torch
from conftest import load, rel

from sionna_rs.phy.mapping import Constellation, pam, pam_gray, qam

SIONNA = load("phy/mapping/constellation.npz")


@pytest.mark.parametrize("k", [2, 4, 6, 8, 10])
def test_qam_matches_sionna(k):
    assert rel(qam(k, dtype=torch.complex128), SIONNA[f"qam/{k}"]) < 1e-14


@pytest.mark.parametrize("k", [1, 2, 3, 4])
def test_pam_matches_sionna(k):
    assert rel(pam(k, dtype=torch.complex128), SIONNA[f"pam/{k}"]) < 1e-14


def test_pam_gray_example():
    # Sionna's docstring example.
    assert pam_gray([1, 0]) == -1


def test_custom_constellation_is_centred_and_normalised():
    points = torch.arange(4.0).to(torch.complex64) * (1 + 1j)
    c = Constellation("custom", 2, points=points, normalize=True, center=True)
    x = c()
    assert abs(x.mean()) < 1e-6
    assert abs(x.abs().square().mean() - 1) < 1e-6


def test_custom_points_are_trainable():
    p = torch.nn.Parameter(qam(4))
    c = Constellation("custom", 4, points=p, normalize=True)
    c().abs().sum().backward()
    assert p.grad is not None


def test_wrong_arguments_are_refused():
    with pytest.raises(ValueError):
        qam(3)
    with pytest.raises(ValueError):
        Constellation("qam", 4, points=qam(4))
    with pytest.raises(ValueError):
        Constellation("custom", 4)
