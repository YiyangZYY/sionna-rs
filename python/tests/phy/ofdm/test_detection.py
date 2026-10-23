"""Tests for `phy/ofdm/detection` wrappers against Sionna 2.2.1."""

import numpy as np
import pytest
import torch
from conftest import gpu, load, rel

from sionna_rs.phy.mimo import StreamManagement
from sionna_rs.phy.ofdm import (
    EPDetector,
    KBestDetector,
    LinearDetector,
    MMSEPICDetector,
    MaximumLikelihoodDetector,
    MaximumLikelihoodDetectorWithPrior,
    PilotPattern,
    ResourceGrid,
)


def _make_grids(f, device):
    cdtype = torch.complex128 if device == "cpu" else torch.complex64
    pp = PilotPattern(f["pilot_mask"], f["pilots"], normalize=False, dtype=cdtype, device=device)
    rg = ResourceGrid(
        num_ofdm_symbols=6,
        fft_size=16,
        subcarrier_spacing=30e3,
        num_tx=2,
        num_streams_per_tx=2,
        cyclic_prefix_length=4,
        num_guard_carriers=(1, 2),
        dc_null=True,
        pilot_pattern=pp,
        dtype=cdtype,
        device=device,
    )
    sm = StreamManagement(f["assoc"], num_streams_per_tx=2)

    pp1 = PilotPattern(f["pilot_mask_1"], f["pilots_1"], normalize=False, dtype=cdtype, device=device)
    rg1 = ResourceGrid(
        num_ofdm_symbols=6,
        fft_size=16,
        subcarrier_spacing=30e3,
        num_tx=1,
        num_streams_per_tx=2,
        cyclic_prefix_length=4,
        num_guard_carriers=(1, 2),
        dc_null=True,
        pilot_pattern=pp1,
        dtype=cdtype,
        device=device,
    )
    sm1 = StreamManagement(np.ones((1, 1), dtype=np.int32), num_streams_per_tx=2)
    return rg, sm, rg1, sm1, cdtype


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_ofdm_detectors_match_sionna(device):
    f = load("phy/ofdm/detection.npz")
    rg, sm, rg1, sm1, cdtype = _make_grids(f, device)
    rdtype = torch.float64 if device == "cpu" else torch.float32
    tol = 1e-10 if device == "cpu" else 5e-3

    y = torch.from_numpy(f["y"]).to(dtype=cdtype, device=device)
    h_hat = torch.from_numpy(f["h_hat"]).to(dtype=cdtype, device=device)
    err_var = torch.from_numpy(f["err_var"]).to(dtype=rdtype, device=device)
    no_vec = torch.from_numpy(f["no_vec"]).to(dtype=rdtype, device=device)
    pr1 = torch.from_numpy(f["prior_bit_1"]).to(dtype=rdtype, device=device)
    y1, h1, ev1 = y[:, :1], h_hat[:, :1, :, :1], err_var[:, :1, :, :1]

    lin = LinearDetector("lmmse", "bit", "app", rg, sm, "qam", 2, dtype=cdtype, device=device)
    assert rel(lin(y, h_hat, err_var, no_vec), f["ofdm_lin"]) < tol

    ml = MaximumLikelihoodDetector("bit", "maxlog", rg, sm, "qam", 2, dtype=cdtype, device=device)
    assert rel(ml(y, h_hat, err_var, no_vec), f["ofdm_ml"]) < tol

    mlp = MaximumLikelihoodDetectorWithPrior("bit", "app", rg1, sm1, "qam", 2, dtype=cdtype, device=device)
    assert rel(mlp(y1, h1, pr1, ev1, no_vec), f["ofdm_mlp"]) < tol

    kb = KBestDetector("bit", 2, k=8, resource_grid=rg, stream_management=sm,
                       constellation_type="qam", num_bits_per_symbol=2,
                       use_real_rep=True, dtype=cdtype, device=device)
    assert rel(kb(y, h_hat, err_var, no_vec), f["ofdm_kbest"]) < tol

    ep = EPDetector("bit", rg, sm, num_bits_per_symbol=2, l=6, beta=0.9, dtype=rdtype, device=device)
    assert rel(ep(y, h_hat, err_var, no_vec), f["ofdm_ep"]) < (1e-5 if device == "cpu" else tol)

    pic = MMSEPICDetector("bit", "maxlog", rg1, sm1, num_iter=2, constellation_type="qam",
                          num_bits_per_symbol=2, dtype=cdtype, device=device)
    assert rel(pic(y1, h1, pr1, ev1, no_vec), f["ofdm_pic"]) < tol
