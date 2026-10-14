"""`RayleighBlockFading`: its layout, its statistics, and that it holds still
over a block (it cannot match Sionna draw for draw)."""

import torch
from conftest import gpu

from sionna_rs.phy.channel import RayleighBlockFading


def test_layout_matches_sionna():
    a, tau = RayleighBlockFading(num_rx=1, num_rx_ant=2, num_tx=3, num_tx_ant=4)(32, 14)
    assert a.shape == (32, 1, 2, 3, 4, 1, 14) and a.dtype == torch.complex64
    assert tau.shape == (32, 1, 3, 1) and tau.dtype == torch.float32
    assert torch.all(tau == 0)


def test_the_coefficient_is_held_over_the_block():
    a, _ = RayleighBlockFading(2, 2, 1, 2)(8, 5)
    assert torch.equal(a, a[..., :1].expand_as(a))


def test_coefficients_are_cn01():
    model = RayleighBlockFading(1, 4, 1, 4, dtype=torch.complex128,
                                generator=torch.Generator().manual_seed(0))
    a, tau = model(50_000, 1)  # 800k coefficients
    assert a.dtype == torch.complex128 and tau.dtype == torch.float64
    assert abs(a.mean().item()) < 0.01
    assert abs((a.abs() ** 2).mean().item() - 1.0) < 0.01
    assert abs((a * a).mean().item()) < 0.01
    # |a|^2 of CN(0, 1) is exponential with mean 1: P(|a|^2 > 1) = 1/e.
    assert abs((a.abs() ** 2 > 1).double().mean().item() - 0.36788) < 0.005


def test_a_generator_makes_draws_repeatable():
    draw = [RayleighBlockFading(1, 2, 1, 2, generator=torch.Generator().manual_seed(9))(4, 3)[0]
            for _ in range(2)]
    assert torch.equal(*draw)


@gpu
def test_on_gpu():
    a, tau = RayleighBlockFading(1, 2, 1, 2, device="cuda")(16, 4)
    assert a.device.type == tau.device.type == "cuda"
