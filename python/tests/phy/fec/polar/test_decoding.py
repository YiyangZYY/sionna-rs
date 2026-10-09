"""Polar decoders (`SC`, `SCL`, `BP`, `5G`) against Sionna 2.2.1's test vectors."""

from pathlib import Path

import numpy as np
import pytest
import torch
from conftest import gpu

from sionna_rs.phy.fec.polar import (
    Polar5GDecoder,
    Polar5GEncoder,
    PolarBPDecoder,
    PolarSCDecoder,
    PolarSCLDecoder,
)

FIXTURE = np.load(Path(__file__).parents[5] / "fixtures" / "phy" / "fec" / "polar" / "decoders.npz")
FROZEN = FIXTURE["base/frozen"]
LLR = torch.from_numpy(FIXTURE["base/llr"])


def test_sc_matches_sionna():
    u_hat = PolarSCDecoder(FROZEN, 64)(LLR)
    assert torch.equal(u_hat.to(torch.uint8), torch.from_numpy(FIXTURE["sc/u_hat"]))


@pytest.mark.parametrize("list_size", [1, 4, 8])
def test_scl_matches_sionna(list_size):
    u_hat = PolarSCLDecoder(FROZEN, 64, list_size=list_size)(LLR)
    assert torch.equal(u_hat.to(torch.uint8), torch.from_numpy(FIXTURE[f"scl_L{list_size}/u_hat"]))


def test_scl_with_crc_matches_sionna():
    llr = torch.from_numpy(FIXTURE["scl_crc/llr"])
    dec = PolarSCLDecoder(FROZEN, 64, list_size=8, crc_degree="CRC11", return_crc_status=True)
    u_hat, ok = dec(llr)
    assert torch.equal(u_hat.to(torch.uint8), torch.from_numpy(FIXTURE["scl_crc/u_hat"]))
    assert torch.equal(ok, torch.from_numpy(FIXTURE["scl_crc/crc_ok"]))


def test_bp_hard_soft_and_gradients_match_sionna():
    bp_hard = PolarBPDecoder(FROZEN, 64, num_iter=10, hard_out=True)
    assert torch.equal(bp_hard(LLR).to(torch.uint8), torch.from_numpy(FIXTURE["bp/hard"]))

    bp_soft = PolarBPDecoder(FROZEN, 64, num_iter=10, hard_out=False)
    llr = LLR.clone().requires_grad_(True)
    soft = bp_soft(llr)
    soft.pow(2).sum().backward()
    assert torch.allclose(soft, torch.from_numpy(FIXTURE["bp/soft"]), rtol=1e-10, atol=1e-10)
    assert torch.allclose(llr.grad, torch.from_numpy(FIXTURE["bp/grad"]), rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("name,k,n,ch,dec_type,ls,ret_crc", [
    ("ul_punct_scl", 40, 160, "uplink", "SCL", 8, True),
    ("ul_short_sc", 100, 180, "uplink", "SC", 8, True),
    ("ul_rep_bp", 64, 600, "uplink", "BP", 8, True),
    ("dl_punct_scl", 32, 180, "downlink", "SCL", 8, True),
    ("dl_short_scl", 80, 160, "downlink", "SCL", 4, False),
    ("dl_rep_sc", 40, 320, "downlink", "SC", 8, False),
])
def test_5g_decoder_matches_sionna(name, k, n, ch, dec_type, ls, ret_crc):
    enc = Polar5GEncoder(k, n, channel_type=ch)
    dec = Polar5GDecoder(enc, dec_type=dec_type, list_size=ls, num_iter=10, return_crc_status=ret_crc)
    llr = torch.from_numpy(FIXTURE[f"5g_{name}/llr"])
    out = dec(llr)
    if ret_crc:
        u_hat, status = out
        assert torch.equal(status, torch.from_numpy(FIXTURE[f"5g_{name}/crc_ok"]))
    else:
        u_hat = out
    assert torch.equal(u_hat.to(torch.uint8), torch.from_numpy(FIXTURE[f"5g_{name}/u_hat"]))


@gpu
@pytest.mark.parametrize("dec_type", ["SC", "SCL", "BP"])
def test_5g_decoders_on_gpu(dec_type):
    enc = Polar5GEncoder(40, 160, channel_type="uplink", device="cuda")
    dec = Polar5GDecoder(enc, dec_type=dec_type, list_size=8, num_iter=10, return_crc_status=True, device="cuda")
    u = torch.randint(0, 2, (4, 40), dtype=torch.float32, device="cuda")
    llr = (2.0 * enc(u) - 1.0) * 6.0  # clean channel logits
    u_hat, status = dec(llr)
    assert torch.equal(u_hat, u)
    assert status.all()
