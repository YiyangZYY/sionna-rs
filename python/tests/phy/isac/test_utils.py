"""Tests for `phy/isac/utils`, compared with Sionna 2.2.1 (`fixtures/phy/isac/utils.npz`)."""

import pytest
import torch
from conftest import gpu, load, rel

from sionna_rs.phy.isac import angular_delay_doppler_spectrum, steering_vectors

F64 = dict(dtype=torch.float64)
DEVICES = ["cpu", pytest.param("cuda", marks=gpu)]


@pytest.fixture(scope="module")
def f():
    return load("phy/isac/utils.npz")


@pytest.mark.parametrize("device", DEVICES)
def test_steering_vectors_match_sionna(f, device):
    t = lambda key: torch.from_numpy(f[key]).to(device)  # noqa: E731
    pos = t("pos")
    out = steering_vectors(pos, t("theta"), t("phi"), 0.05, **F64)
    assert out.shape == (4, 5, 6) and rel(out, f["sv_cartesian"]) < 1e-13
    out = steering_vectors(pos, t("theta_p"), t("phi_p"), 0.05, mode="paired", **F64)
    assert out.shape == (3, 2, 6) and rel(out, f["sv_paired"]) < 1e-13
    assert rel(steering_vectors(pos, 0.7, -1.2, 0.03, **F64), f["sv_numbers"]) < 1e-13
    # Unit norm.
    norms = steering_vectors(pos, t("theta"), t("phi"), 0.05, **F64).abs().square().sum(-1)
    assert torch.allclose(norms, torch.ones_like(norms))


@pytest.mark.parametrize("tag", ["many", "rx", "tx"])
@pytest.mark.parametrize("device", DEVICES)
def test_spectrum_matches_sionna(f, tag, device):
    t = lambda key: torch.from_numpy(f[f"{tag}_{key}"]).to(device)  # noqa: E731
    h, rx, tx = t("h"), t("rx"), t("tx")
    assert rel(angular_delay_doppler_spectrum(h, rx, tx), f[f"{tag}_paired"]) < 1e-12
    assert rel(angular_delay_doppler_spectrum(h, rx[:, :1], tx), f[f"{tag}_paired_one"]) < 1e-12
    out = angular_delay_doppler_spectrum(h, rx[:, :3], tx[:4], mode="cartesian")
    assert rel(out, f[f"{tag}_cartesian"]) < 1e-12


def test_a_steered_point_target_peaks_at_its_direction():
    pos = torch.stack([torch.zeros(8), torch.arange(8) * 0.5, torch.zeros(8)], -1).double()
    target = steering_vectors(pos, torch.pi / 2, 0.4, 1.0, **F64)  # [1, 1, 8]
    # A rank-one channel from that direction at one delay-Doppler bin.
    h = (target.reshape(8, 1) * target.reshape(1, 8).conj()).reshape(1, 8, 1, 8, 1, 1)
    phis = torch.linspace(-1.0, 1.0, 81, **F64)
    bank = steering_vectors(pos, torch.pi / 2, phis, 1.0, **F64).reshape(81, 8)
    spectrum = angular_delay_doppler_spectrum(h, bank, bank.conj()).flatten()
    assert phis[spectrum.argmax()].item() == pytest.approx(0.4, abs=0.0126)


def test_arguments_are_checked():
    pos = torch.zeros(2, 3)
    with pytest.raises(ValueError, match=r"\[num_ant, 3\]"):
        steering_vectors(torch.zeros(2, 2), 0.1, 0.1, 1.0)
    with pytest.raises(ValueError, match=r"\[0, pi\]"):
        steering_vectors(pos, 4.0, 0.1, 1.0)
    with pytest.raises(ValueError, match="strictly positive"):
        steering_vectors(pos, 0.1, 0.1, -1.0)
    with pytest.raises(ValueError, match="mode"):
        steering_vectors(pos, 0.1, 0.1, 1.0, mode="polar")
    h = torch.zeros(1, 2, 1, 2, 1, 1, dtype=torch.complex64)
    with pytest.raises(ValueError, match="direction counts"):
        angular_delay_doppler_spectrum(h, torch.ones(3, 2), torch.ones(2, 2))
    with pytest.raises(TypeError, match="complex"):
        angular_delay_doppler_spectrum(h.real, torch.ones(3, 2), torch.ones(3, 2))
