"""Tests for `links/coded_ofdm`: CPU/GPU Philox parity, CUDA-graph capture,
and end-to-end TDL coded-OFDM BLER parity against Sionna 2.2.1."""

import math

import pytest
import torch
from conftest import gpu, load

from sionna_rs._ops.links import coded_ofdm as fused_ofdm
from sionna_rs.links import CodedOFDMLink, simulate_ber
from sionna_rs.phy.channel.tr38901 import TDL
from sionna_rs.phy.mapping import Constellation
from sionna_rs.phy.ofdm import ResourceGrid


@pytest.mark.parametrize("num_tx_ant,num_rx_ant", [(1, 2), (2, 1)])
def test_coded_ofdm_rejects_multiple_antennas(num_tx_ant, num_rx_ant):
    rg = ResourceGrid(3, 16, 15e3)
    tdl = TDL("A", 300e-9, 3.5e9, num_tx_ant=num_tx_ant, num_rx_ant=num_rx_ant)
    link = CodedOFDMLink(rg, tdl, fec=None)
    with pytest.raises(ValueError, match="SISO"):
        link(2, 0.0)


def test_coded_ofdm_rejects_pilot_only_grid():
    rg = ResourceGrid(1, 16, 15e3, pilot_pattern="kronecker", pilot_ofdm_symbol_indices=[0])
    with pytest.raises(ValueError, match="data resource element"):
        CodedOFDMLink(rg, TDL("A", 300e-9, 3.5e9), fec=None)


@gpu
def test_coded_ofdm_rejects_tdl_on_another_device():
    rg = ResourceGrid(3, 16, 15e3, device="cuda")
    link = CodedOFDMLink(rg, TDL("A", 300e-9, 3.5e9), fec=None, device="cuda")
    with pytest.raises(ValueError, match="same device"):
        link(2, 0.0)


@gpu
@pytest.mark.parametrize("num_bits", [2, 4, 6, 8])
@pytest.mark.parametrize("method", ["app", "maxlog"])
def test_gpu_matches_cpu_fused_ofdm_channel_and_demapper(num_bits, method):
    torch.manual_seed(num_bits)
    const = Constellation("qam", num_bits)
    pts = torch.view_as_real(const.points).contiguous()
    bits = torch.randint(0, 2, (100, num_bits), dtype=torch.uint8)
    h = torch.randn(100, dtype=torch.complex64)
    llr_cpu = fused_ofdm.map_fading_awgn_demap(
        bits, pts, h, no=0.35, seed=12345, offset=77, method=method
    )
    llr_gpu = fused_ofdm.map_fading_awgn_demap(
        bits.cuda(), pts.cuda(), h.cuda(), no=0.35, seed=12345, offset=77, method=method
    )
    assert torch.allclose(llr_gpu.cpu(), llr_cpu, rtol=1e-4, atol=1e-4)


@gpu
def test_coded_ofdm_channel_cuda_graph_capture_and_replay():
    const = Constellation("qam", 4, device="cuda")
    pts = torch.view_as_real(const.points).contiguous()
    bits = torch.randint(0, 2, (64, 4), dtype=torch.uint8, device="cuda")
    h = torch.randn(64, dtype=torch.complex64, device="cuda")
    fused_ofdm.map_fading_awgn_demap(bits, pts, h, no=0.25, seed=9, offset=0, method="app")
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fused_ofdm.map_fading_awgn_demap(bits, pts, h, no=0.25, seed=9, offset=0, method="app")
    bits.copy_(torch.randint(0, 2, (64, 4), dtype=torch.uint8, device="cuda"))
    h.copy_(torch.randn(64, dtype=torch.complex64, device="cuda"))
    graph.replay()
    torch.cuda.synchronize()
    expected = fused_ofdm.map_fading_awgn_demap(bits, pts, h, no=0.25, seed=9, offset=0, method="app")
    assert torch.equal(out, expected)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_coded_ofdm_tdl_bler_matches_sionna(device):
    ref = load("links/coded_ofdm/tdl_bler.npz")
    ebno_db = [float(x) for x in ref["ebno_db"]]
    n_ref = int(ref["num_blocks"])
    batch_size, max_mc_iter = (256, 4) if device == "cuda" else (64, 8)
    n_test = batch_size * max_mc_iter

    rg = ResourceGrid(
        num_ofdm_symbols=int(ref["num_ofdm_symbols"]),
        fft_size=int(ref["fft_size"]),
        subcarrier_spacing=float(ref["subcarrier_spacing"]),
        cyclic_prefix_length=int(ref["cp_length"]),
        num_guard_carriers=tuple(int(x) for x in ref["num_guard_carriers"]),
        dc_null=True,
        device=device,
    )
    gen = torch.Generator(device=device).manual_seed(321)
    tdl = TDL(model="A", delay_spread=300e-9, carrier_frequency=3.5e9,
              min_speed=3.0, max_speed=3.0, device=device, generator=gen)
    link = CodedOFDMLink(
        rg, tdl,
        num_bits_per_symbol=int(ref["num_bits_per_symbol"]),
        k=int(ref["k"]),
        fec="ldpc",
        num_iter=int(ref["num_iter"]),
        cn_update="boxplus-phi",
        demapping_method="app",
        device=device,
    )
    _, bler = simulate_ber(link, ebno_db, batch_size=batch_size, max_mc_iter=max_mc_iter, seed=99)

    for snr, p_rs, p_ref in zip(ebno_db, bler.tolist(), ref["bler"].tolist()):
        pooled = (n_test * p_rs + n_ref * p_ref) / (n_test + n_ref)
        var = max(pooled * (1.0 - pooled), 1.0 / n_test)
        se = math.sqrt(var * (1.0 / n_test + 1.0 / n_ref))
        assert abs(p_rs - p_ref) <= 4.0 * se, (
            f"TDL OFDM BLER mismatch at {snr:.1f} dB on {device}: "
            f"sionna-rs={p_rs:.4f}, Sionna={p_ref:.4f}, 4*SE={4.0 * se:.4f}"
        )
