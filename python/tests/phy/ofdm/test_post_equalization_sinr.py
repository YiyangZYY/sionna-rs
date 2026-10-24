"""Tests for `LMMSEPostEqualizationSINR` against Sionna 2.2.1 and a closed form."""

import numpy as np
import pytest
import torch
from conftest import gpu, load, rel

from sionna_rs.phy.mimo import StreamManagement
from sionna_rs.phy.ofdm import LMMSEPostEqualizationSINR, ResourceGrid


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_lmmse_post_equalization_sinr_matches_sionna(device):
    f = load("phy/ofdm/post_equalization_sinr.npz")
    rg = ResourceGrid(3, 8, 30e3, num_tx=2, num_streams_per_tx=2, dtype=torch.complex128)
    sm = StreamManagement(np.eye(2, dtype=np.int32), 2)
    sinr = LMMSEPostEqualizationSINR(rg, sm)
    h, h_hat, no = (torch.from_numpy(f[k]).to(device) for k in ("h", "h_hat", "no"))

    out = sinr(h, no)
    assert out.shape == (2, 3, 8, 2, 2) and not out.is_complex()
    assert rel(out, f["sinr"]) < 1e-12
    assert rel(sinr(h, 0.2), f["sinr_scalar_no"]) < 1e-12
    assert rel(sinr(h, no, h_eff_hat=h_hat), f["sinr_hat"]) < 1e-12
    assert rel(sinr(h, no, interference_whitening=False), f["sinr_no_whitening"]) < 1e-12


def test_one_stream_without_interference_gets_the_matched_filter_snr():
    # One transmitter, one stream: the LMMSE filter is a scaled matched filter,
    # so the SINR is ||h||^2 / no on every resource element.
    rg = ResourceGrid(2, 4, 15e3, dtype=torch.complex128)
    sm = StreamManagement(np.ones((1, 1), dtype=np.int32), 1)
    h = torch.randn(3, 1, 4, 1, 1, 2, 4, dtype=torch.complex128)
    no = 0.3
    out = LMMSEPostEqualizationSINR(rg, sm)(h, no)
    expected = h.abs().square().sum(dim=2).squeeze(2).squeeze(2) / no  # [batch, 1, sym, sc]
    assert rel(out[..., 0, 0], expected[:, 0]) < 1e-12
