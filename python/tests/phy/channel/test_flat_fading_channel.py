"""Flat-fading channels: `ApplyFlatFadingChannel` against Sionna 2.2.1, and
the random parts statistically (they cannot match Sionna draw for draw)."""

import pytest
import torch
from conftest import gpu, load, rel

from sionna_rs.phy.channel import (AWGN, ApplyFlatFadingChannel, FlatFadingChannel,
                                   GenerateFlatFadingChannel, KroneckerModel)

REF = load("phy/channel/flat_fading.npz")


@pytest.mark.parametrize("precision,tol", [("single", 1e-6), ("double", 1e-14)])
def test_apply_matches_sionna(precision, tol):
    x, h = (torch.from_numpy(REF[f"{precision}_{name}"]) for name in ("x", "h"))
    y = ApplyFlatFadingChannel()(x, h)
    assert y.dtype == x.dtype
    assert rel(y, REF[f"{precision}_y"]) < tol


def test_generated_entries_are_cn01():
    gen = GenerateFlatFadingChannel(4, 16, generator=torch.Generator().manual_seed(0))
    h = gen(20_000)  # 1.28M entries: the moments below hold to about 1e-3
    assert h.shape == (20_000, 16, 4) and h.dtype == torch.complex64
    assert abs(h.mean().item()) < 0.01
    assert abs((h.abs() ** 2).mean().item() - 1.0) < 0.01
    assert abs((h * h).mean().item()) < 0.01  # circular: E[h^2] = 0
    assert abs((h.real ** 2).mean().item() - 0.5) < 0.01


def test_generation_applies_spatial_correlation():
    r_rx = torch.tensor([[1.0, 0.8], [0.8, 1.0]], dtype=torch.complex64)
    gen = GenerateFlatFadingChannel(1, 2, KroneckerModel(r_rx=r_rx),
                                    generator=torch.Generator().manual_seed(0))
    h = gen(200_000)[..., 0]  # [batch, 2]
    assert abs((h[:, 0] * h[:, 1].conj()).mean().item() - 0.8) < 0.01


def test_noise_has_the_requested_variance():
    x = torch.ones(100_000, 2, dtype=torch.complex64)
    chn = FlatFadingChannel(2, 4, return_channel=True, generator=torch.Generator().manual_seed(3))
    y, h = chn(x, no=0.3)
    assert y.shape == (100_000, 4) and h.shape == (100_000, 4, 2)
    n = y - (h @ x.unsqueeze(-1)).squeeze(-1)
    assert abs((n.abs() ** 2).mean().item() - 0.3) < 0.01
    # Two unit-power streams through CN(0, 1) gains, plus noise.
    assert abs((y.abs() ** 2).mean().item() - 2.3) < 0.03


def test_without_noise_the_output_is_h_x():
    x = torch.randn(10, 3, dtype=torch.complex128)
    y, h = FlatFadingChannel(3, 5, return_channel=True, dtype=torch.complex128)(x)
    assert torch.equal(y, (h @ x.unsqueeze(-1)).squeeze(-1))


def test_a_generator_makes_draws_repeatable():
    x = torch.ones(8, 2, dtype=torch.complex64)
    runs = [FlatFadingChannel(2, 2, generator=torch.Generator().manual_seed(5))(x, 0.1)
            for _ in range(2)]
    assert torch.equal(*runs)
    awgn = [AWGN(torch.Generator().manual_seed(5))(x, 0.1) for _ in range(2)]
    assert torch.equal(*awgn)


@gpu
def test_on_gpu():
    x = torch.ones(1000, 2, dtype=torch.complex64, device="cuda")
    y, h = FlatFadingChannel(2, 4, return_channel=True, device="cuda")(x, no=0.1)
    assert y.device.type == h.device.type == "cuda"
    assert y.shape == (1000, 4)
