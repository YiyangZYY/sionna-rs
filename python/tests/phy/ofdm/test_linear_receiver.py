"""Tests for `phy/ofdm/channel_estimation`, `phy/ofdm/equalization`, and an
end-to-end 2x2 coded MIMO-OFDM link over CDL with LS estimation and LMMSE."""

import math

import numpy as np
import pytest
import torch
from conftest import gpu, load, rel

from sionna_rs.phy.channel import OFDMChannel
from sionna_rs.phy.channel.tr38901 import AntennaArray, CDL
from sionna_rs.phy.fec.ldpc import LDPC5GDecoder, LDPC5GEncoder
from sionna_rs.phy.mapping import BinarySource, Demapper, Mapper
from sionna_rs.phy.mimo import StreamManagement
from sionna_rs.phy.ofdm import (
    LMMSEEqualizer,
    LSChannelEstimator,
    MFEqualizer,
    NearestNeighborInterpolator,
    PilotPattern,
    ResourceGrid,
    ResourceGridMapper,
    ZFEqualizer,
)
from sionna_rs.links.coded_ofdm import ebno_db_to_no_ofdm


def _make_unit_grid(f, device):
    pp = PilotPattern(
        f["pilot_mask"],
        f["pilots"],
        normalize=False,
        dtype=torch.complex128,
        device=device,
    )
    rg = ResourceGrid(
        num_ofdm_symbols=14,
        fft_size=32,
        subcarrier_spacing=30e3,
        num_tx=2,
        num_streams_per_tx=2,
        cyclic_prefix_length=6,
        num_guard_carriers=(3, 4),
        dc_null=True,
        pilot_pattern=pp,
        dtype=torch.complex128,
        device=device,
    )
    return rg


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_ls_channel_estimator_matches_sionna(device):
    f = load("phy/ofdm/linear_receiver.npz")
    rg = _make_unit_grid(f, device)
    y = torch.from_numpy(f["y"]).to(device)
    no_vec = torch.from_numpy(f["no_vec"]).to(device)

    for name, kwargs in [
        ("nn", {"interpolation_type": "nn"}),
        ("lin", {"interpolation_type": "lin"}),
        ("lin_time_avg", {"interpolation_type": "lin_time_avg"}),
        ("nn_time_avg", {
            "interpolation_type": None,
            "interpolator": NearestNeighborInterpolator(rg.pilot_pattern, time_avg=True),
        }),
    ]:
        est = LSChannelEstimator(rg, **kwargs).to(device)
        h_hat, err_var = est(y, no_vec)
        assert rel(h_hat, f[f"ls_{name}_h"]) < 1e-12, f"h_hat mismatch for {name}"
        assert rel(err_var, f[f"ls_{name}_ev"]) < 1e-12, f"err_var mismatch for {name}"


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_ofdm_equalizers_match_sionna(device):
    f = load("phy/ofdm/linear_receiver.npz")
    rg = _make_unit_grid(f, device)
    sm = StreamManagement(f["assoc"], num_streams_per_tx=2)

    y = torch.from_numpy(f["y"]).to(device)
    h_hat = torch.from_numpy(f["ls_lin_h"]).to(device)
    err_var = torch.from_numpy(f["ls_lin_ev"]).to(device)
    no_vec = torch.from_numpy(f["no_vec"]).to(device)

    for name, eq in [
        ("lmmse_w", LMMSEEqualizer(rg, sm, whiten_interference=True)),
        ("lmmse_nw", LMMSEEqualizer(rg, sm, whiten_interference=False)),
        ("zf", ZFEqualizer(rg, sm)),
        ("mf", MFEqualizer(rg, sm)),
    ]:
        eq = eq.to(device)
        x_hat, no_eff = eq(y, h_hat, err_var, no_vec)
        assert rel(x_hat, f[f"eq_{name}_x"]) < 1e-12, f"x_hat mismatch for {name}"
        assert rel(no_eff, f[f"eq_{name}_no"]) < 1e-12, f"no_eff mismatch for {name}"


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_2x2_cdl_ls_lmmse_bler_matches_sionna(device):
    """End-to-end 2x2 coded MIMO-OFDM link over CDL-A with LS estimation and
    LMMSE equalization, verified against Sionna 2.2.1's BLER fixture within 4 SE."""
    f = load("phy/ofdm/linear_receiver_bler.npz")
    ebno_dbs = f["ebno_db"]
    ref_blers = f["bler"]
    n_ref = int(f["num_blocks"])

    torch.manual_seed(1337)
    carrier_frequency = 3.5e9
    delay_spread = 100e-9
    speed = 3.0
    num_bits_per_symbol = 4  # 16-QAM
    coderate = 0.5

    rg = ResourceGrid(
        num_ofdm_symbols=14,
        fft_size=64,
        subcarrier_spacing=30e3,
        num_tx=1,
        num_streams_per_tx=2,
        cyclic_prefix_length=6,
        num_guard_carriers=(5, 6),
        dc_null=True,
        pilot_pattern="kronecker",
        pilot_ofdm_symbol_indices=[2, 11],
        dtype=torch.complex64,
        device=device,
    )
    sm = StreamManagement(np.ones((1, 1), dtype=np.int32), num_streams_per_tx=2)

    ut_array = AntennaArray(
        num_rows=1, num_cols=1, polarization="dual", polarization_type="cross",
        antenna_pattern="omni", carrier_frequency=carrier_frequency,
        dtype=torch.float32, device=device,
    )
    bs_array = AntennaArray(
        num_rows=1, num_cols=1, polarization="dual", polarization_type="cross",
        antenna_pattern="38.901", carrier_frequency=carrier_frequency,
        dtype=torch.float32, device=device,
    )
    cdl = CDL(
        model="A", delay_spread=delay_spread, carrier_frequency=carrier_frequency,
        ut_array=ut_array, bs_array=bs_array, direction="downlink",
        min_speed=speed, max_speed=speed, dtype=torch.float32, device=device,
    )

    n = int(rg.num_data_symbols * num_bits_per_symbol)
    k = int(round(n * coderate))
    assert k == int(f["k"]) and n == int(f["n"])

    binary_source = BinarySource(dtype=torch.float32, device=device)
    encoder = LDPC5GEncoder(k, n).to(device)
    decoder = LDPC5GDecoder(encoder, hard_out=True, num_iter=20).to(device)
    mapper = Mapper("qam", num_bits_per_symbol, dtype=torch.complex64, device=device)
    rg_mapper = ResourceGridMapper(rg)
    channel = OFDMChannel(cdl, rg, normalize_channel=True, return_channel=False)
    ls_est = LSChannelEstimator(rg, interpolation_type="lin").to(device)
    lmmse_eq = LMMSEEqualizer(rg, sm, whiten_interference=True).to(device)
    demapper = Demapper("app", "qam", num_bits_per_symbol, dtype=torch.complex64, device=device)

    # Fewer batches on CPU to keep pytest fast; GPU runs full 2000 slots (4000 blocks).
    if device == "cpu":
        batch_size, num_batches = 64, 4  # 512 codewords per point
    else:
        batch_size, num_batches = 200, 10  # 4000 codewords per point

    with torch.no_grad():
        for ebno_db, ref_bler in zip(ebno_dbs, ref_blers):
            no = ebno_db_to_no_ofdm(float(ebno_db), num_bits_per_symbol, coderate, rg)
            block_errors = 0
            total_blocks = 0
            for _ in range(num_batches):
                b = binary_source([batch_size, 1, rg.num_streams_per_tx, k])
                c = encoder(b)
                x = mapper(c)
                x_rg = rg_mapper(x)
                y = channel(x_rg, no)
                h_hat, err_var = ls_est(y, no)
                x_hat, no_eff = lmmse_eq(y, h_hat, err_var, no)
                llr = demapper(x_hat, no_eff)
                b_hat = decoder(llr)
                errs = (b != b_hat).any(dim=-1)
                block_errors += int(errs.sum().item())
                total_blocks += errs.numel()

            bler = block_errors / total_blocks
            p_pool = (block_errors + ref_bler * n_ref) / (total_blocks + n_ref)
            se = math.sqrt(max(p_pool * (1.0 - p_pool), 1e-6) * (1.0 / total_blocks + 1.0 / n_ref))
            assert abs(bler - ref_bler) <= 4.0 * se, (
                f"Eb/N0={ebno_db} dB ({device}): bler={bler:.4f} vs Sionna {ref_bler:.4f} "
                f"(diff={abs(bler - ref_bler):.4f}, 4*SE={4.0 * se:.4f})"
            )
