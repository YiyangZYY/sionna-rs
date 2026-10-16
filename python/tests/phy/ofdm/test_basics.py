"""Tests for `phy/ofdm` basics and `phy/mimo/stream_management` against Sionna 2.2.1."""

import math

import numpy as np
import pytest
import torch
from conftest import gpu, load, rel

from sionna_rs.phy.channel import (
    ApplyOFDMChannel,
    ApplyTimeChannel,
    cir_to_ofdm_channel,
    cir_to_time_channel,
    subcarrier_frequencies,
)
from sionna_rs.phy.mimo import StreamManagement
from sionna_rs.phy.ofdm import (
    EmptyPilotPattern,
    KroneckerPilotPattern,
    OFDMDemodulator,
    OFDMModulator,
    PilotPattern,
    RemoveNulledSubcarriers,
    ResourceGrid,
    ResourceGridDemapper,
    ResourceGridMapper,
)


def test_stream_management_matches_sionna():
    f = load("phy/ofdm/basics.npz")
    sm = StreamManagement(f["sm_assoc"], num_streams_per_tx=2)
    assert sm.num_rx == 2 and sm.num_tx == 4
    assert sm.num_streams_per_rx == 4
    assert sm.num_interfering_streams_per_rx == 4
    assert np.array_equal(sm.precoding_ind, f["sm_precoding_ind"])
    assert np.array_equal(sm.stream_association, f["sm_stream_assoc"])
    assert np.array_equal(sm.detection_desired_ind, f["sm_det_des"])
    assert np.array_equal(sm.detection_undesired_ind, f["sm_det_undes"])
    assert np.array_equal(sm.tx_stream_ids, f["sm_tx_stream_ids"])
    assert np.array_equal(sm.rx_stream_ids, f["sm_rx_stream_ids"])
    assert np.array_equal(sm.stream_ind, f["sm_stream_ind"])


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_resource_grid_mapper_demapper_and_remover_match_sionna(device):
    f = load("phy/ofdm/basics.npz")
    sm = StreamManagement(f["sm_assoc"], num_streams_per_tx=2)
    pp = PilotPattern(f["rg_mask"], f["rg_pilots_raw"], normalize=True,
                      dtype=torch.complex128, device=device)
    assert rel(pp.pilots, f["rg_pilots_norm"]) < 1e-12

    rg = ResourceGrid(
        num_ofdm_symbols=6, fft_size=32, subcarrier_spacing=30e3,
        num_tx=4, num_streams_per_tx=2, cyclic_prefix_length=6,
        num_guard_carriers=(3, 4), dc_null=True, pilot_pattern=pp,
        dtype=torch.complex128, device=device,
    )
    assert np.array_equal(rg.build_type_grid().cpu().numpy(), f["rg_type"])
    assert np.array_equal(rg.effective_subcarrier_ind, f["rg_eff_sc"])
    assert rg.num_effective_subcarriers == 24
    assert rg.num_zero_symbols == (32 - 24) * 6
    assert math.isclose(rg.bandwidth, 32 * 30e3)
    assert math.isclose(rg.ofdm_symbol_duration, (1.0 + 6 / 32) / 30e3)
    assert rg.num_time_samples == (32 + 6) * 6

    mapper = ResourceGridMapper(rg)
    demapper = ResourceGridDemapper(rg, sm)
    remover = RemoveNulledSubcarriers(rg)

    x_data = torch.from_numpy(f["rg_x_data"]).to(device)
    rg_mapped = mapper(x_data)
    assert rel(rg_mapped, f["rg_mapped"]) < 1e-12
    assert rel(remover(rg_mapped), f["rg_removed"]) < 1e-12

    y_rx_5d = torch.from_numpy(f["rg_y_rx_5d"]).to(device)
    y_rx_6d = torch.from_numpy(f["rg_y_rx_6d"]).to(device)
    assert rel(demapper(y_rx_5d), f["rg_demapped_5d"]) < 1e-12
    assert rel(demapper(y_rx_6d), f["rg_demapped_6d"]) < 1e-12


def test_empty_and_kronecker_pilot_patterns():
    rg_empty = ResourceGrid(num_ofdm_symbols=14, fft_size=64, subcarrier_spacing=30e3)
    assert isinstance(rg_empty.pilot_pattern, EmptyPilotPattern)
    assert rg_empty.num_pilot_symbols == 0
    assert rg_empty.num_data_symbols == 14 * 64

    rg = ResourceGrid(
        num_ofdm_symbols=14, fft_size=64, subcarrier_spacing=30e3,
        num_tx=2, num_streams_per_tx=2, num_guard_carriers=(4, 4),
        dc_null=False, pilot_pattern="kronecker", pilot_ofdm_symbol_indices=[2, 11],
        generator=torch.Generator().manual_seed(7),
    )
    assert isinstance(rg.pilot_pattern, KroneckerPilotPattern)
    pilots = rg.pilot_pattern.pilots
    # Unit average energy per stream after normalization.
    energy = pilots.abs().square().mean(dim=-1)
    assert torch.allclose(energy, torch.ones_like(energy), atol=1e-6)
    # Non-overlapping nonzero pilot positions across all (tx, stream) pairs.
    nonzero = (pilots.abs() > 0).reshape(-1, pilots.shape[-1])
    assert torch.all(nonzero.sum(dim=0) == 1)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_ofdm_modulator_and_demodulator_match_sionna(device):
    f = load("phy/ofdm/basics.npz")
    x = torch.from_numpy(f["mod_x"]).to(device)

    mod_s = OFDMModulator(cyclic_prefix_length=8)
    demod_s = OFDMDemodulator(fft_size=32, l_min=-6, cyclic_prefix_length=8,
                              dtype=torch.complex128, device=device)
    assert rel(mod_s(x), f["mod_y_scalar"]) < 1e-12
    y_tail = torch.from_numpy(f["demod_y_tail"]).to(device)
    assert rel(demod_s(y_tail), f["demod_x_scalar"]) < 1e-12

    cp_var = f["mod_cp_var"]
    mod_v = OFDMModulator(cyclic_prefix_length=cp_var)
    demod_v = OFDMDemodulator(fft_size=32, l_min=-4, cyclic_prefix_length=cp_var,
                              dtype=torch.complex128, device=device)
    y_var = mod_v(x)
    assert rel(y_var, f["mod_y_var"]) < 1e-12
    assert rel(demod_v(y_var), f["demod_x_var"]) < 1e-12


@pytest.mark.parametrize("cp", [0, 12, [10, 8, 8, 8]])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_ofdm_modulator_demodulator_roundtrip(cp, device):
    gen = torch.Generator().manual_seed(3)
    x = torch.complex(torch.randn(2, 1, 2, 4, 32, generator=gen),
                      torch.randn(2, 1, 2, 4, 32, generator=gen)).to(device)
    mod = OFDMModulator(cyclic_prefix_length=cp)
    demod = OFDMDemodulator(fft_size=32, l_min=0, cyclic_prefix_length=cp, device=device)
    assert torch.allclose(demod(mod(x)), x, atol=1e-5, rtol=1e-5)


def test_ofdm_time_and_frequency_channels_agree_within_cp():
    """For a time-invariant multi-tap channel whose taps lie inside the CP,
    OFDMModulator -> ApplyTimeChannel -> OFDMDemodulator matches ApplyOFDMChannel."""
    fft_size, num_ofdm, cp = 64, 4, 16
    df = 30e3
    bw = fft_size * df
    l_min, l_max = 0, 8
    l_tot = l_max - l_min + 1

    gen = torch.Generator().manual_seed(99)
    # Integer-sample path delays inside [0, 4] so sinc taps are exact Kronecker deltas.
    tau = torch.tensor([0.0, 2.0 / bw, 5.0 / bw], dtype=torch.float64).reshape(1, 1, 1, 3)
    a_base = torch.complex(torch.randn(1, 1, 2, 1, 2, 3, 1, generator=gen, dtype=torch.float64),
                           torch.randn(1, 1, 2, 1, 2, 3, 1, generator=gen, dtype=torch.float64))
    num_time = (fft_size + cp) * num_ofdm
    a_freq = a_base.expand(-1, -1, -1, -1, -1, -1, num_ofdm)
    a_time = a_base.expand(-1, -1, -1, -1, -1, -1, num_time + l_tot - 1)

    freqs = subcarrier_frequencies(fft_size, df, dtype=torch.float64)
    h_freq = cir_to_ofdm_channel(freqs, a_freq, tau)
    h_time = cir_to_time_channel(bw, a_time, tau, l_min, l_max)

    x_freq = torch.complex(torch.randn(1, 1, 2, num_ofdm, fft_size, generator=gen, dtype=torch.float64),
                           torch.randn(1, 1, 2, num_ofdm, fft_size, generator=gen, dtype=torch.float64))
    y_freq = ApplyOFDMChannel()(x_freq, h_freq)

    x_time = OFDMModulator(cp)(x_freq)
    y_time = ApplyTimeChannel(num_time, l_tot)(x_time, h_time)
    y_from_time = OFDMDemodulator(fft_size, l_min=l_min, cyclic_prefix_length=cp,
                                  dtype=torch.complex128)(y_time)

    assert rel(y_from_time, y_freq) < 1e-12
