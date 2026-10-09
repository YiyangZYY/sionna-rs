"""`PolarEncoder` and `Polar5GEncoder` against Sionna 2.2.1's test vectors."""

from pathlib import Path

import numpy as np
import pytest
import torch
from conftest import gpu

from sionna_rs.phy.fec.polar.encoding import Polar5GEncoder, PolarEncoder

FIXTURE = np.load(Path(__file__).parents[5] / "fixtures" / "phy" / "fec" / "polar" / "encoder.npz")


@pytest.mark.parametrize("k,n", [(16, 32), (64, 128), (100, 256)])
def test_polar_encoder_matches_sionna(k, n):
    frozen = FIXTURE[f"polar_{k}_{n}/frozen"]
    u = torch.from_numpy(FIXTURE[f"polar_{k}_{n}/u"]).float()
    c_ref = torch.from_numpy(FIXTURE[f"polar_{k}_{n}/c"]).float()
    c = PolarEncoder(frozen, n)(u)
    assert torch.equal(c, c_ref)


@pytest.mark.parametrize("name,k,n,ch", [
    ("ul_crc6_short", 15, 48, "uplink"),
    ("ul_punct", 40, 160, "uplink"),
    ("ul_short", 100, 180, "uplink"),
    ("ul_rep", 64, 600, "uplink"),
    ("dl_punct", 32, 180, "downlink"),
    ("dl_short", 80, 160, "downlink"),
    ("dl_rep", 40, 320, "downlink"),
])
def test_polar_5g_encoder_matches_sionna(name, k, n, ch):
    enc = Polar5GEncoder(k, n, channel_type=ch)
    assert enc.n_polar == int(FIXTURE[f"5g_{name}/n_polar"])
    assert enc.k_polar == int(FIXTURE[f"5g_{name}/k_polar"])
    assert np.array_equal(enc.frozen_pos, FIXTURE[f"5g_{name}/frozen"])
    u = torch.from_numpy(FIXTURE[f"5g_{name}/u"]).float()
    c_ref = torch.from_numpy(FIXTURE[f"5g_{name}/c"]).float()
    assert torch.equal(enc(u), c_ref)


@gpu
def test_polar_5g_encoder_on_gpu():
    enc = Polar5GEncoder(40, 160, channel_type="uplink", device="cuda")
    u = torch.from_numpy(FIXTURE["5g_ul_punct/u"]).float().cuda()
    c_ref = torch.from_numpy(FIXTURE["5g_ul_punct/c"]).float().cuda()
    assert torch.equal(enc(u), c_ref)
