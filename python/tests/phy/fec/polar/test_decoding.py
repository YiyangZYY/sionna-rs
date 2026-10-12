"""Polar decoders (`SC`, `SCL`, `BP`, `5G`) against Sionna 2.2.1's test vectors."""

from pathlib import Path

import numpy as np
import pytest
import torch
from conftest import gpu, rel
from torch import Tensor

from sionna_rs._ops.phy.fec import polar as engine
from sionna_rs.phy.fec.polar import (
    Polar5GDecoder,
    Polar5GEncoder,
    PolarBPDecoder,
    PolarEncoder,
    PolarSCDecoder,
    PolarSCLDecoder,
    generate_5g_ranking,
)

FIXTURE = np.load(Path(__file__).parents[5] / "fixtures" / "phy" / "fec" / "polar" / "decoders.npz")
FROZEN = FIXTURE["base/frozen"]
LLR = torch.from_numpy(FIXTURE["base/llr"])


def test_sc_matches_sionna():
    u_hat = PolarSCDecoder(FROZEN, 64)(LLR)
    assert torch.equal(u_hat.to(torch.uint8), torch.from_numpy(FIXTURE["sc/u_hat"]))


@pytest.mark.parametrize("list_size", [1, 4, 8])
def test_scl_matches_sionna(list_size):
    u_hat = PolarSCLDecoder(FROZEN, 64, list_size=list_size)(LLR)
    assert torch.equal(u_hat.to(torch.uint8), torch.from_numpy(FIXTURE[f"scl_L{list_size}/u_hat"]))


def test_scl_with_crc_matches_sionna():
    llr = torch.from_numpy(FIXTURE["scl_crc/llr"])
    dec = PolarSCLDecoder(FROZEN, 64, list_size=8, crc_degree="CRC11", return_crc_status=True)
    u_hat, ok = dec(llr)
    assert torch.equal(u_hat.to(torch.uint8), torch.from_numpy(FIXTURE["scl_crc/u_hat"]))
    assert torch.equal(ok, torch.from_numpy(FIXTURE["scl_crc/crc_ok"]))


def test_bp_hard_soft_and_gradients_match_sionna():
    bp_hard = PolarBPDecoder(FROZEN, 64, num_iter=10, hard_out=True)
    assert torch.equal(bp_hard(LLR).to(torch.uint8), torch.from_numpy(FIXTURE["bp/hard"]))

    bp_soft = PolarBPDecoder(FROZEN, 64, num_iter=10, hard_out=False)
    llr = LLR.clone().requires_grad_(True)
    soft = bp_soft(llr)
    soft.pow(2).sum().backward()
    assert torch.allclose(soft, torch.from_numpy(FIXTURE["bp/soft"]), rtol=1e-10, atol=1e-10)
    assert torch.allclose(llr.grad, torch.from_numpy(FIXTURE["bp/grad"]), rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("name,k,n,ch,dec_type,ls,ret_crc", [
    ("ul_punct_scl", 40, 160, "uplink", "SCL", 8, True),
    ("ul_short_sc", 100, 180, "uplink", "SC", 8, True),
    ("ul_rep_bp", 64, 600, "uplink", "BP", 8, True),
    ("dl_punct_scl", 32, 180, "downlink", "SCL", 8, True),
    ("dl_short_scl", 80, 160, "downlink", "SCL", 4, False),
    ("dl_rep_sc", 40, 320, "downlink", "SC", 8, False),
])
def test_5g_decoder_matches_sionna(name, k, n, ch, dec_type, ls, ret_crc):
    enc = Polar5GEncoder(k, n, channel_type=ch)
    dec = Polar5GDecoder(enc, dec_type=dec_type, list_size=ls, num_iter=10, return_crc_status=ret_crc)
    llr = torch.from_numpy(FIXTURE[f"5g_{name}/llr"])
    out = dec(llr)
    if ret_crc:
        u_hat, status = out
        assert torch.equal(status, torch.from_numpy(FIXTURE[f"5g_{name}/crc_ok"]))
    else:
        u_hat = out
    assert torch.equal(u_hat.to(torch.uint8), torch.from_numpy(FIXTURE[f"5g_{name}/u_hat"]))


@gpu
@pytest.mark.parametrize("dec_type", ["SC", "SCL", "BP"])
def test_5g_decoders_on_gpu(dec_type):
    enc = Polar5GEncoder(40, 160, channel_type="uplink", device="cuda")
    dec = Polar5GDecoder(enc, dec_type=dec_type, list_size=8, num_iter=10, return_crc_status=True, device="cuda")
    u = torch.randint(0, 2, (4, 40), dtype=torch.float32, device="cuda")
    llr = (2.0 * enc(u) - 1.0) * 6.0  # clean channel logits
    u_hat, status = dec(llr)
    assert torch.equal(u_hat, u)
    assert status.all()


# ---------------------------------------------------------------------------
# The Rust engine against the PyTorch path

def _noisy(n: int, batch: int, snr: float, seed: int) -> Tensor:
    """Logits of random codewords of the (n, n/2) 5G code, with noise."""
    g = torch.Generator().manual_seed(seed)
    frozen = generate_5g_ranking(n // 2, n)[0]
    u = torch.zeros(batch, n, dtype=torch.float64)
    u[:, np.setdiff1d(np.arange(n), frozen)] = torch.randint(0, 2, (batch, n // 2), generator=g).double()
    x = PolarEncoder(frozen, n)(u[:, np.setdiff1d(np.arange(n), frozen)])
    return frozen, snr * (2 * x - 1) + torch.randn(batch, n, generator=g, dtype=torch.float64)


@pytest.mark.parametrize("n", [32, 256])
def test_engine_and_pytorch_agree_on_sc(n, monkeypatch):
    frozen, llr = _noisy(n, 200, 1.0, n)
    got = PolarSCDecoder(frozen, n)(llr)
    monkeypatch.setattr(engine, "runs", lambda llr: False)
    assert torch.equal(got, PolarSCDecoder(frozen, n)(llr))


@pytest.mark.parametrize("n,list_size", [(32, 1), (64, 4), (256, 8)])
def test_engine_and_pytorch_agree_on_scl(n, list_size, monkeypatch):
    frozen, llr = _noisy(n, 200, 1.0, n + list_size)
    dec = PolarSCLDecoder(frozen, n, list_size=list_size, crc_degree="CRC11",
                          return_crc_status=True)
    u_hat, ok = dec(llr)
    bits, pm = engine.decode_scl(llr, dec._frozen_mask, list_size, dec.llr_max)
    monkeypatch.setattr(engine, "runs", lambda llr: False)
    u_pt, ok_pt = dec(llr)
    assert torch.equal(u_hat, u_pt) and torch.equal(ok, ok_pt)
    # PyTorch keeps every path twice (the 2L candidates of the next split), so
    # its sorted metrics come in equal pairs; the engine's are one of each.
    _, pm_pt = dec._decode((-llr).clamp(-dec.llr_max, dec.llr_max))
    assert rel(pm, pm_pt[:, ::2].numpy()) < 1e-12


@pytest.mark.parametrize("n", [32, 256])
def test_engine_and_pytorch_agree_on_bp(n, monkeypatch):
    frozen, llr = _noisy(n, 100, 1.0, n)
    dec = PolarBPDecoder(frozen, n, num_iter=12, hard_out=False)
    got = dec(llr)
    monkeypatch.setattr(engine, "runs", lambda llr: False)
    assert rel(got, dec(llr).numpy()) < 1e-12


def test_engine_in_single_precision_computes_in_double():
    frozen, llr = _noisy(64, 50, 1.0, 3)
    dec = PolarBPDecoder(frozen, 64, num_iter=8, hard_out=False)
    assert torch.equal(dec(llr.float()), dec(llr.float().double()).float())


# ---------------------------------------------------------------------------
# GPU kernels against the CPU reference, and the operation contract

@gpu
def test_gpu_sc_matches_reference():
    u_ref = PolarSCDecoder(FROZEN, 64)(LLR.float())
    u_gpu = PolarSCDecoder(FROZEN, 64, device="cuda")(LLR.float().cuda())
    assert torch.equal(u_gpu.cpu(), u_ref)


@gpu
@pytest.mark.parametrize("list_size", [1, 4, 8])
def test_gpu_scl_matches_reference(list_size):
    u_ref = PolarSCLDecoder(FROZEN, 64, list_size=list_size)(LLR.float())
    u_gpu = PolarSCLDecoder(FROZEN, 64, list_size=list_size, device="cuda")(LLR.float().cuda())
    assert torch.equal(u_gpu.cpu(), u_ref)


@gpu
def test_gpu_scl_with_crc_matches_reference():
    llr = torch.from_numpy(FIXTURE["scl_crc/llr"]).float()
    u_ref, ok_ref = PolarSCLDecoder(FROZEN, 64, list_size=8, crc_degree="CRC11", return_crc_status=True)(llr)
    u_gpu, ok_gpu = PolarSCLDecoder(FROZEN, 64, list_size=8, crc_degree="CRC11", return_crc_status=True, device="cuda")(llr.cuda())
    assert torch.equal(u_gpu.cpu(), u_ref)
    assert torch.equal(ok_gpu.cpu(), ok_ref)


@gpu
def test_gpu_bp_matches_reference():
    soft_ref = PolarBPDecoder(FROZEN, 64, num_iter=10, hard_out=False)(LLR.float())
    soft_gpu = PolarBPDecoder(FROZEN, 64, num_iter=10, hard_out=False, device="cuda")(LLR.float().cuda())
    assert torch.allclose(soft_gpu.cpu(), soft_ref, rtol=1e-4, atol=1e-4)


@gpu
@pytest.mark.parametrize("batch", [1, 7, 64, 100])
def test_gpu_decodes_any_batch_size(batch):
    torch.manual_seed(batch)
    llr = torch.randn(batch, 64)
    assert torch.equal(
        PolarSCDecoder(FROZEN, 64, device="cuda")(llr.cuda()).cpu(),
        PolarSCDecoder(FROZEN, 64)(llr),
    )
    assert torch.equal(
        PolarSCLDecoder(FROZEN, 64, list_size=4, device="cuda")(llr.cuda()).cpu(),
        PolarSCLDecoder(FROZEN, 64, list_size=4)(llr),
    )


@gpu
@pytest.mark.parametrize("kind", ["SC", "SCL", "BP"])
def test_polar_cuda_graph_capture_and_replay(kind):
    if kind == "SC":
        dec = PolarSCDecoder(FROZEN, 64, device="cuda")
    elif kind == "SCL":
        dec = PolarSCLDecoder(FROZEN, 64, list_size=4, device="cuda")
    else:
        dec = PolarBPDecoder(FROZEN, 64, num_iter=6, hard_out=False, device="cuda")
    llr = torch.randn(64, 64, device="cuda")
    dec(llr)  # warm up kernel cache before capturing
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = dec(llr)
    llr.copy_(torch.randn_like(llr))
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, dec(llr))
