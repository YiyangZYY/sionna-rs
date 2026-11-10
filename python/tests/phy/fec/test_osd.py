"""Tests for `OSDecoder`, compared with Sionna 2.2.1 (`fixtures/phy/fec/osd.npz`)."""

import numpy as np
import pytest
import torch
from conftest import gpu, load

from sionna_rs._ops.phy.fec import linear as ops
from sionna_rs.phy.fec.coding import load_parity_check_examples
from sionna_rs.phy.fec.linear import LinearEncoder, OSDecoder

F64 = dict(dtype=torch.float64)
CASES = ((0, (0, 1, 4), False), (1, (0, 1, 2), True), (3, (1, 2), False))


@pytest.fixture(scope="module")
def f():
    return load("phy/fec/osd.npz")


@pytest.fixture(params=["engine", "reference"])
def path(request, monkeypatch):
    """Runs a test through the Rust engine and through the PyTorch reference."""
    if request.param == "reference":
        monkeypatch.setattr(ops, "runs", lambda llr, t=0: False)
    return request.param


@pytest.mark.parametrize("pcm_id, orders, from_pcm", CASES)
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_decoder_matches_sionna(f, pcm_id, orders, from_pcm, device, path):
    pcm = load_parity_check_examples(pcm_id)[0]
    llr = torch.from_numpy(f[f"code{pcm_id}_llr"]).to(torch.float64).to(device)
    for t in orders:
        enc_mat = pcm if from_pcm else f[f"code{pcm_id}_gm"]
        dec = OSDecoder(enc_mat, t=t, is_pcm=from_pcm, **F64, device=device)
        assert np.array_equal(dec(llr).cpu().numpy(), f[f"code{pcm_id}_t{t}"]), t


def test_higher_orders_never_do_worse(f, path):
    gm = f["code1_gm"]
    llr = torch.from_numpy(f["code1_llr"]).to(torch.float64)
    cw = torch.from_numpy(f["code1_cw"]).to(torch.float64)
    errors = [(OSDecoder(gm, t=t, **F64)(llr) != cw).sum().item() for t in (0, 1, 2)]
    assert errors[0] >= errors[1] >= errors[2]


def test_full_order_is_maximum_likelihood(path):
    """With t = k every codeword is a candidate."""
    enc = LinearEncoder(np.array([[1, 0, 0, 0, 1, 1, 0], [0, 1, 0, 0, 0, 1, 1],
                                  [0, 0, 1, 0, 1, 1, 1], [0, 0, 0, 1, 1, 0, 1]]), **F64)
    words = enc(torch.tensor([[(m >> i) & 1 for i in range(4)] for m in range(16)],
                             dtype=torch.float64))
    llr = torch.randn(20, 7, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    penalty = torch.log1p(torch.exp(llr[:, None] * (1 - 2 * words[None]))).sum(-1)
    ml = words[penalty.argmin(dim=1)]
    assert torch.equal(OSDecoder(encoder=enc, t=4, **F64)(llr), ml)


def test_float32_and_batch_dimensions(f, path):
    gm = f["code3_gm"]
    llr = torch.from_numpy(f["code3_llr"])  # float32
    out = OSDecoder(gm, t=1)(llr.reshape(2, 4, -1))
    assert out.dtype == torch.float32 and out.shape == (2, 4, 100)
    assert np.array_equal(out.reshape(8, -1).numpy(), f["code3_t1"])


def test_the_engine_sees_the_sizes(f, monkeypatch):
    calls = []
    real = ops._linear

    class Recorder:
        def decode_osd(self, *args):
            calls.append(args[6:])
            real.decode_osd(*args)

    monkeypatch.setattr(ops, "_linear", Recorder())
    OSDecoder(f["code0_gm"], t=2)(torch.zeros(3, 7))
    OSDecoder(f["code0_gm"])(torch.zeros(0, 7))
    assert calls == [(3, 4, 7, 2, "float32", "cpu", 0, 0)]


@pytest.mark.skipif(not (torch.cuda.is_available() and ops._native.HAS_CUDA),
                    reason="requires CUDA")
def test_gpu_kernel_matches_cpu_and_captures_in_cuda_graph(f):
    for pcm_id, orders in [(0, (0, 1, 2, 4)), (1, (0, 1, 2)), (3, (0, 1, 2))]:
        gm = f[f"code{pcm_id}_gm"]
        llr = torch.from_numpy(f[f"code{pcm_id}_llr"]).float()
        # Test batch > 64 to exercise multi-block launch + padding.
        llr_big = llr.repeat(10, 1)
        for t in orders:
            dec_cpu = OSDecoder(gm, t=t)
            dec_gpu = OSDecoder(gm, t=t, device="cuda")
            out_cpu = dec_cpu(llr_big)
            out_gpu = dec_gpu(llr_big.cuda()).cpu()
            assert torch.equal(out_gpu, out_cpu), f"code{pcm_id} t={t}"

    # CUDA-graph capture test.
    dec = OSDecoder(f["code1_gm"], t=1, device="cuda")
    x = torch.randn(64, dec.n, device="cuda")
    ref = dec(x)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        y = dec(x)
    graph.replay()
    assert torch.equal(y, ref)


def test_arguments_are_checked():
    gm = load_parity_check_examples(0)[0]
    with pytest.raises(ValueError, match="binary"):
        OSDecoder(np.array([[0, 2], [1, 0]]))
    with pytest.raises(TypeError, match="t must be int"):
        OSDecoder(gm, t=1.5, is_pcm=True)
    with pytest.raises(ValueError, match="enc_mat cannot be None"):
        OSDecoder()
    with pytest.raises(ValueError, match="size n=7"):
        OSDecoder(gm, is_pcm=True)(torch.zeros(1, 8))
    with pytest.raises(ValueError, match="uint8"):
        ops.decode_osd(torch.zeros(1, 7), torch.zeros(4, 7), 1)
