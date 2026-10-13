"""Tests for `links/coded_qam`: Philox CPU/GPU parity, CUDA-graph capture,
analytical uncoded QPSK BER, and 5G LDPC / Polar coded-QAM links."""

import math

import pytest
import torch
from conftest import gpu, load

from sionna_rs._ops.links import coded_qam as fused_channel
from sionna_rs.links import CodedQAMLink, ebno_db_to_no, simulate_ber
from sionna_rs.phy.channel import AWGN
from sionna_rs.phy.mapping import Constellation


@gpu
@pytest.mark.parametrize("num_bits", [2, 4, 6, 8])
@pytest.mark.parametrize("method", ["app", "maxlog"])
def test_gpu_matches_cpu_philox_channel_and_demapper(num_bits, method):
    torch.manual_seed(num_bits)
    const = Constellation("qam", num_bits)
    pts = torch.view_as_real(const.points).contiguous()
    bits = torch.randint(0, 2, (100, num_bits), dtype=torch.uint8)
    llr_cpu = fused_channel.map_awgn_demap(bits, pts, no=0.35, seed=12345, offset=77, method=method)
    llr_gpu = fused_channel.map_awgn_demap(bits.cuda(), pts.cuda(), no=0.35, seed=12345, offset=77,
                                           method=method)
    assert torch.allclose(llr_gpu.cpu(), llr_cpu, rtol=1e-4, atol=1e-4)


@gpu
def test_coded_qam_channel_cuda_graph_capture_and_replay():
    const = Constellation("qam", 4, device="cuda")
    pts = torch.view_as_real(const.points).contiguous()
    bits = torch.randint(0, 2, (64, 4), dtype=torch.uint8, device="cuda")
    fused_channel.map_awgn_demap(bits, pts, no=0.25, seed=9, offset=0, method="app")
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fused_channel.map_awgn_demap(bits, pts, no=0.25, seed=9, offset=0, method="app")
    bits.copy_(torch.randint(0, 2, (64, 4), dtype=torch.uint8, device="cuda"))
    graph.replay()
    torch.cuda.synchronize()
    expected = fused_channel.map_awgn_demap(bits, pts, no=0.25, seed=9, offset=0, method="app")
    assert torch.equal(out, expected)


def test_uncoded_qpsk_ber_matches_analytical_erfc():
    ebno_db = 4.0
    link = CodedQAMLink(k=200, n=200, num_bits_per_symbol=2, fec=None, device="cpu")
    ber, _ = simulate_ber(link, [ebno_db], batch_size=200, max_mc_iter=10, seed=1)
    expected = 0.5 * math.erfc(math.sqrt(10.0 ** (ebno_db / 10.0)))
    assert abs(float(ber[0]) - expected) < 0.003


@pytest.mark.parametrize("fec", ["ldpc", "polar"])
def test_coded_qam_link_waterfall_cpu(fec):
    k, n = (100, 200) if fec == "ldpc" else (40, 160)
    link = CodedQAMLink(k=k, n=n, num_bits_per_symbol=4, fec=fec, num_iter=10,
                        polar_dec_type="SCL", list_size=4, device="cpu")
    ber, bler = simulate_ber(link, [-2.0, 10.0], batch_size=8, max_mc_iter=2, seed=42)
    assert ber[0] > 0.01
    assert ber[1] == 0.0 and bler[1] == 0.0


@gpu
@pytest.mark.parametrize("fec", ["ldpc", "polar"])
def test_coded_qam_link_waterfall_gpu(fec):
    k, n = (500, 1000) if fec == "ldpc" else (40, 160)
    link = CodedQAMLink(k=k, n=n, num_bits_per_symbol=4, fec=fec, num_iter=15,
                        polar_dec_type="SC", device="cuda")
    ber, bler = simulate_ber(link, [-2.0, 10.0], batch_size=64, max_mc_iter=2, seed=7)
    assert ber[0] > 0.01
    assert ber[1] == 0.0 and bler[1] == 0.0


def test_awgn_variance_and_ebno_conversion():
    assert math.isclose(ebno_db_to_no(0.0, 4, 0.5), 0.5)
    x = torch.zeros(100_000, dtype=torch.complex64)
    y = AWGN()(x, 0.4)
    assert abs(float((y.abs() ** 2).mean()) - 0.4) < 0.02


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_coded_qam_bler_matches_sionna(device):
    ref = load("links/coded_qam/bler.npz")
    ebno_db = [float(x) for x in ref["ebno_db"]]
    n_ref = int(ref["num_blocks"])
    batch_size, max_mc_iter = 128, 8
    n_test = batch_size * max_mc_iter

    link = CodedQAMLink(
        k=int(ref["k"]),
        n=int(ref["n"]),
        num_bits_per_symbol=int(ref["num_bits_per_symbol"]),
        fec="ldpc",
        num_iter=int(ref["num_iter"]),
        cn_update="boxplus-phi",
        demapping_method="app",
        device=device,
    )
    _, bler = simulate_ber(
        link, ebno_db, batch_size=batch_size, max_mc_iter=max_mc_iter, seed=123
    )

    for snr, p_rs, p_ref in zip(ebno_db, bler.tolist(), ref["bler"].tolist()):
        pooled = (n_test * p_rs + n_ref * p_ref) / (n_test + n_ref)
        var = max(pooled * (1.0 - pooled), 1.0 / n_test)
        se = math.sqrt(var * (1.0 / n_test + 1.0 / n_ref))
        assert abs(p_rs - p_ref) <= 4.0 * se, (
            f"BLER mismatch at {snr:.1f} dB on {device}: "
            f"sionna-rs={p_rs:.4f}, Sionna={p_ref:.4f}, 4*SE={4.0 * se:.4f}"
        )
