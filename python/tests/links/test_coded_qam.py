"""Tests for `links/coded_qam`: Philox CPU/GPU parity, CUDA-graph capture,
analytical uncoded QPSK BER over AWGN and Rayleigh, and 5G LDPC / Polar
coded-QAM links against Sionna."""

import math

import pytest
import torch
from conftest import gpu, load

from sionna_rs._ops.links import coded_qam as fused_channel
from sionna_rs.links import CodedQAMLink, ebno_db_to_no, simulate_ber
from sionna_rs.phy.channel import AWGN
from sionna_rs.phy.mapping import Constellation


@pytest.mark.parametrize("name", ["batch_size", "max_mc_iter", "num_target_block_errors"])
@pytest.mark.parametrize("value", [0, -1])
def test_simulate_ber_rejects_invalid_sample_limits(name, value):
    link = CodedQAMLink(k=20, n=20, fec=None)
    options = dict(batch_size=1, max_mc_iter=1)
    options[name] = value
    with pytest.raises(ValueError, match=name):
        simulate_ber(link, [0.0], **options)


def test_coded_qam_rejects_empty_codewords():
    with pytest.raises(ValueError, match="positive"):
        CodedQAMLink(k=0, n=0, fec=None)


@gpu
@pytest.mark.parametrize("num_bits", [2, 4, 6, 8])
@pytest.mark.parametrize("method", ["app", "maxlog"])
@pytest.mark.parametrize("channel", ["awgn", "rayleigh"])
def test_gpu_matches_cpu_philox_channel_and_demapper(num_bits, method, channel):
    torch.manual_seed(num_bits)
    const = Constellation("qam", num_bits)
    pts = torch.view_as_real(const.points).contiguous()
    bits = torch.randint(0, 2, (100, num_bits), dtype=torch.uint8)
    kw = dict(no=0.35, seed=12345, offset=77, method=method, channel=channel)
    llr_cpu = fused_channel.map_channel_demap(bits, pts, **kw)
    llr_gpu = fused_channel.map_channel_demap(bits.cuda(), pts.cuda(), **kw)
    assert torch.allclose(llr_gpu.cpu(), llr_cpu, rtol=1e-4, atol=1e-4)


@gpu
@pytest.mark.parametrize("channel", ["awgn", "rayleigh"])
def test_coded_qam_channel_cuda_graph_capture_and_replay(channel):
    const = Constellation("qam", 4, device="cuda")
    pts = torch.view_as_real(const.points).contiguous()
    bits = torch.randint(0, 2, (64, 4), dtype=torch.uint8, device="cuda")
    kw = dict(no=0.25, seed=9, offset=0, method="app", channel=channel)
    fused_channel.map_channel_demap(bits, pts, **kw)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fused_channel.map_channel_demap(bits, pts, **kw)
    bits.copy_(torch.randint(0, 2, (64, 4), dtype=torch.uint8, device="cuda"))
    graph.replay()
    torch.cuda.synchronize()
    expected = fused_channel.map_channel_demap(bits, pts, **kw)
    assert torch.equal(out, expected)


def test_rayleigh_fading_matches_its_closed_form_and_differs_from_awgn():
    # Uncoded BPSK-like QPSK over Rayleigh with perfect CSI has bit error rate
    # (1 - sqrt(g / (1 + g))) / 2 at Eb/N0 = g (Proakis 14.3).
    ebno_db = 6.0
    link = CodedQAMLink(k=400, n=400, num_bits_per_symbol=2, fec=None, channel="rayleigh")
    ber, _ = simulate_ber(link, [ebno_db], batch_size=250, max_mc_iter=10, seed=4)
    g = 10.0 ** (ebno_db / 10.0)
    expected = 0.5 * (1.0 - math.sqrt(g / (1.0 + g)))  # 0.0367 with 10^6 bits: SE 2e-4
    assert abs(float(ber[0]) - expected) < 0.002
    awgn = CodedQAMLink(k=400, n=400, num_bits_per_symbol=2, fec=None)
    assert float(simulate_ber(awgn, [ebno_db], 250, 10, seed=4)[0][0]) < expected / 5


def test_an_unknown_channel_is_refused():
    with pytest.raises(ValueError, match="channel"):
        CodedQAMLink(k=100, n=200, channel="rician")
    bits = torch.zeros(4, 2, dtype=torch.uint8)
    pts = torch.view_as_real(Constellation("qam", 2).points).contiguous()
    with pytest.raises(ValueError, match="channel"):
        fused_channel.map_channel_demap(bits, pts, no=0.1, channel="rician")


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
@pytest.mark.parametrize("channel,fixture", [("awgn", "bler.npz"),
                                             ("rayleigh", "bler_rayleigh.npz")])
def test_coded_qam_bler_matches_sionna(device, channel, fixture):
    ref = load(f"links/coded_qam/{fixture}")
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
        channel=channel,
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
            f"BLER mismatch over {channel} at {snr:.1f} dB on {device}: "
            f"sionna-rs={p_rs:.4f}, Sionna={p_ref:.4f}, 4*SE={4.0 * se:.4f}"
        )
