"""Ensure fused link kernels never receive inputs on different devices."""

import pytest
import torch

from sionna_rs._ops.links.coded_ofdm import map_fading_awgn_demap
from sionna_rs._ops.links.coded_qam import map_channel_demap


def test_coded_qam_checks_devices_before_dispatch():
    bits = torch.zeros(4, 2, dtype=torch.uint8)
    points = torch.empty(4, 2, device="meta")
    with pytest.raises(ValueError, match="same device"):
        map_channel_demap(bits, points, no=0.1)


@pytest.mark.parametrize("mismatch", ["points", "h"])
def test_coded_ofdm_checks_devices_before_dispatch(mismatch):
    bits = torch.zeros(4, 2, dtype=torch.uint8)
    points = torch.empty(4, 2, device="meta" if mismatch == "points" else "cpu")
    h = torch.empty(4, dtype=torch.complex64, device="meta" if mismatch == "h" else "cpu")
    with pytest.raises(ValueError, match="same device"):
        map_fading_awgn_demap(bits, points, h, no=0.1)
