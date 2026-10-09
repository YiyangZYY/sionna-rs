"""`CRCEncoder` and `CRCDecoder` against Sionna 2.2.1's test vectors."""

from pathlib import Path

import numpy as np
import pytest
import torch
from conftest import gpu

from sionna_rs.phy.fec.crc import POLYNOMIALS, CRCDecoder, CRCEncoder

FIXTURE = np.load(Path(__file__).parents[4] / "fixtures" / "phy" / "fec" / "crc" / "crc.npz")


@pytest.mark.parametrize("poly", list(POLYNOMIALS))
def test_crc_matches_sionna(poly):
    u = torch.from_numpy(FIXTURE[f"{poly}/u"]).float()
    c_ref = torch.from_numpy(FIXTURE[f"{poly}/c"]).float()
    bad = torch.from_numpy(FIXTURE[f"{poly}/bad"]).float()
    valid_ref = torch.from_numpy(FIXTURE[f"{poly}/valid"])
    bad_valid_ref = torch.from_numpy(FIXTURE[f"{poly}/bad_valid"])

    enc = CRCEncoder(poly, k=u.shape[-1])
    dec = CRCDecoder(enc)

    c = enc(u)
    assert torch.equal(c, c_ref)
    u_hat, valid = dec(c)
    assert torch.equal(u_hat, u)
    assert torch.equal(valid, valid_ref)
    _, bad_valid = dec(bad)
    assert torch.equal(bad_valid, bad_valid_ref)


def test_dynamic_k_and_arbitrary_batch_shape():
    enc = CRCEncoder("CRC24C")
    dec = CRCDecoder(enc)
    for shape in [(2, 3, 17), (5, 40)]:
        u = torch.randint(0, 2, shape, dtype=torch.float32)
        c = enc(u)
        assert c.shape == (*shape[:-1], shape[-1] + 24)
        u_hat, valid = dec(c)
        assert torch.equal(u_hat, u)
        assert valid.shape == (*shape[:-1], 1) and valid.all()


def test_invalid_inputs_are_refused():
    with pytest.raises(ValueError):
        CRCEncoder("CRC99")
    dec = CRCDecoder(CRCEncoder("CRC6"))
    with pytest.raises(ValueError):
        dec(torch.zeros(2, 5))


@gpu
def test_crc_on_gpu():
    u = torch.from_numpy(FIXTURE["CRC24C/u"]).float().cuda()
    c_ref = torch.from_numpy(FIXTURE["CRC24C/c"]).float().cuda()
    enc = CRCEncoder("CRC24C", k=u.shape[-1], device="cuda")
    dec = CRCDecoder(enc)
    c = enc(u)
    assert torch.equal(c, c_ref)
    u_hat, valid = dec(c)
    assert torch.equal(u_hat, u) and valid.all()
