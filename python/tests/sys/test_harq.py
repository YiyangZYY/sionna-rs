"""HARQ sampling from Sionna 2.2.1's sionna/sys/phy_abstraction.py."""

import pytest
import torch
from conftest import gpu

from sionna_rs._ops.sys import phy_abstraction as ops
from sionna_rs.phy.nr.utils import MCSDecoderNR, calculate_tb_size
from sionna_rs.sys import PHYAbstraction


@pytest.mark.parametrize("device,dtype", [
    ("cpu", torch.float64),
    pytest.param("cuda", torch.float32, marks=gpu),
])
def test_native_harq_uses_transport_block_error_probability(device, dtype):
    # At the top of the SINR grid, MCS 27 still has a small positive BLER.
    # Multiple code blocks make the transport block error probability larger.
    rng = torch.Generator(device=device).manual_seed(42)
    model = PHYAbstraction(device=device, dtype=dtype, generator=rng)
    mcs = torch.tensor([3, 27], dtype=torch.int32, device=device)
    num_re = torch.tensor([256, 50000], dtype=torch.int32, device=device)
    sinr = torch.full((256, 2), 1e6, device=device, dtype=dtype)
    assert ops.runs(sinr, model.bler_table_interp)

    order, rate = MCSDecoderNR(device=device)(mcs, torch.ones_like(mcs), torch.zeros_like(mcs))
    tb_size, cb_size, num_cb, *_ = calculate_tb_size(
        order, rate, num_coded_bits=order * num_re, return_cw_length=False, device=device,
    )
    expected_bler = model.get_bler(mcs.expand_as(sinr), 1, 0, cb_size.expand_as(sinr), sinr)
    expected_tbler = 1 - (1 - expected_bler) ** num_cb
    assert 0 < expected_bler[0, 1] < expected_tbler[0, 1] < 1

    draws = torch.rand(sinr.shape, device=device, dtype=dtype,
                       generator=torch.Generator(device=device).manual_seed(42))
    bits, harq, _, tbler, bler = model(
        mcs.expand_as(sinr), sinr_eff=sinr, num_allocated_re=num_re.expand_as(sinr),
    )
    torch.testing.assert_close(bler, expected_bler)
    torch.testing.assert_close(tbler, expected_tbler)
    expected_ack = (draws >= expected_tbler).int()
    assert expected_ack[:, 1].unique().numel() == 2
    torch.testing.assert_close(harq, expected_ack)
    torch.testing.assert_close(bits, expected_ack * tb_size)
