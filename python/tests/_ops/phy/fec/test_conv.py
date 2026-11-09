"""The convolutional-code ops at the boundary with the engine, and which path
the encoder and decoders take. The engine is replaced by a `Recorder` that
notes each call and then runs the real engine."""

import pytest
import torch

from sionna_rs._ops.phy.fec import conv as ops
from sionna_rs.phy.fec.conv import BCJRDecoder, ConvEncoder, ViterbiDecoder


class Recorder:
    """Stands in for `_native.phy.fec.conv`."""

    def __init__(self, engine):
        self.engine, self.calls = engine, []

    def __getattr__(self, name):
        def call(*args):
            # The operation, then everything after the pointers.
            pointers = {"encode": 4, "decode_viterbi": 9, "decode_bcjr": 10}[name]
            self.calls.append((name, *args[pointers:]))
            getattr(self.engine, name)(*args)
        return call


@pytest.fixture
def engine(monkeypatch):
    recorder = Recorder(ops._conv)
    monkeypatch.setattr(ops, "_conv", recorder)
    return recorder


def test_the_engine_sees_the_sizes_and_options(engine):
    enc = ConvEncoder(rate=1 / 2, constraint_length=4, terminate=True)
    cw = enc(torch.zeros(3, 10))
    llr = 2 * cw - 1
    ViterbiDecoder(encoder=enc, method="hard")(cw)
    BCJRDecoder(encoder=enc, algorithm="maxlog", dtype=torch.float64)(llr)
    device = ("cpu", 0, 0)
    assert engine.calls == [
        ("encode", 3, 8, 2, 13, 3, "float32", *device),
        ("decode_viterbi", 3, 8, 2, 13, True, True, "float32", *device),
        ("decode_bcjr", 3, 8, 2, 13, "maxlog", True, "float64", *device),
    ]


def test_batch_dimensions_are_flattened_and_restored(engine):
    enc = ConvEncoder()
    cw = enc(torch.randint(0, 2, (2, 3, 12)).float())
    assert cw.shape == (2, 3, 24)
    assert BCJRDecoder(encoder=enc, hard_out=False)(cw).shape == (2, 3, 12)
    assert engine.calls[0][1] == 6


def test_a_gradient_through_soft_bcjr_decodes_in_pytorch(engine):
    enc = ConvEncoder()
    llr = torch.randn(4, 20, requires_grad=True)
    BCJRDecoder(encoder=enc, hard_out=False)(llr).sum().backward()
    assert engine.calls == [] and llr.grad is not None
    BCJRDecoder(encoder=enc)(llr)  # hard decisions need none
    ViterbiDecoder(encoder=enc)(llr)
    with torch.no_grad():
        BCJRDecoder(encoder=enc, hard_out=False)(llr)
    assert [c[0] for c in engine.calls] == ["decode_bcjr", "decode_viterbi", "decode_bcjr"]


def test_float32_matches_the_pytorch_reference(monkeypatch):
    g = torch.Generator().manual_seed(2)
    enc = ConvEncoder(gen_poly=("1011", "1101"), rsc=True, terminate=True)
    llr = 2.0 * (2 * enc(torch.randint(0, 2, (5, 30), generator=g).float()) - 1)
    llr = llr + 1.5 * torch.randn(llr.shape, generator=g)
    dec = BCJRDecoder(encoder=enc, hard_out=False, algorithm="log")
    fast = dec(llr)
    monkeypatch.setattr(ops, "runs", lambda x: False)
    assert torch.allclose(fast, dec(llr), rtol=1e-5, atol=1e-5)


def test_an_empty_batch_is_fine(engine):
    enc = ConvEncoder(terminate=True)
    assert enc(torch.zeros(0, 8)).shape == (0, 20)
    assert ViterbiDecoder(encoder=enc)(torch.zeros(0, 20)).shape == (0, 8)
    assert BCJRDecoder(encoder=enc)(torch.zeros(0, 20)).shape == (0, 8)


def test_bad_inputs_are_refused():
    tr = ConvEncoder().trellis
    with pytest.raises(ValueError, match="0 or 1"):
        ops.encode(torch.full((1, 4), 2.0), tr.to_nodes, tr.op_by_fromnode, 2, 0)
    with pytest.raises(ValueError, match="int32"):
        ops.decode_viterbi(torch.zeros(1, 4), tr.to_nodes.long(), tr.op_by_fromnode, 2,
                           False, False)
    with pytest.raises(ValueError, match="llr_a"):
        ops.decode_bcjr(torch.zeros(1, 4), torch.zeros(1, 3), tr.to_nodes, tr.op_by_fromnode,
                        2, "map", False)


def test_gpu_padding_does_not_change_results(monkeypatch):
    from sionna_rs._ops import launch
    g = torch.Generator().manual_seed(7)
    enc = ConvEncoder(gen_poly=("1011", "1101"), rsc=True, terminate=True)
    bits = torch.randint(0, 2, (5, 20), generator=g).float()
    cw_ref = enc(bits)
    llr = 2.0 * (2 * cw_ref - 1) + 0.8 * torch.randn(cw_ref.shape, generator=g)
    vit = ViterbiDecoder(encoder=enc)
    bcjr = BCJRDecoder(encoder=enc, hard_out=False, algorithm="log")
    v_ref, b_ref = vit(llr), bcjr(llr)

    monkeypatch.setattr(launch, "block_rows", lambda t: 64)
    assert torch.equal(enc(bits), cw_ref)
    assert torch.equal(vit(llr), v_ref)
    assert torch.allclose(bcjr(llr), b_ref, rtol=1e-6, atol=1e-6)


@pytest.mark.skipif(not (torch.cuda.is_available() and ops._native.HAS_CUDA),
                    reason="requires CUDA")
def test_gpu_kernels_match_cpu_and_capture_in_cuda_graph():
    g = torch.Generator().manual_seed(11)
    for rsc, terminate in [(False, False), (True, True)]:
        enc = ConvEncoder(gen_poly=("1011", "1101"), rsc=rsc, terminate=terminate)
        bits = torch.randint(0, 2, (70, 32), generator=g).float()
        cw_cpu = enc(bits)
        cw_gpu = enc(bits.cuda())
        assert torch.equal(cw_gpu.cpu(), cw_cpu)

        llr = 1.5 * (2 * cw_cpu - 1) + 1.2 * torch.randn(cw_cpu.shape, generator=g)
        for method in ("soft_llr", "hard"):
            x = cw_cpu if method == "hard" else llr
            vit = ViterbiDecoder(encoder=enc, method=method)
            assert torch.equal(vit(x.cuda()).cpu(), vit(x))

        for alg in ("map", "log", "maxlog"):
            bcjr = BCJRDecoder(encoder=enc, hard_out=False, algorithm=alg)
            out_cpu = bcjr(llr)
            out_gpu = bcjr(llr.cuda()).cpu()
            assert torch.allclose(out_gpu, out_cpu, rtol=1e-4, atol=1e-4), alg

    # CUDA-graph capture of BCJR (used inside TurboDecoder).
    enc = ConvEncoder(gen_poly=("1011", "1101"), rsc=True, terminate=True)
    bcjr = BCJRDecoder(encoder=enc, hard_out=False, algorithm="maxlog")
    x = torch.randn(64, 46, device="cuda")
    ref = bcjr(x)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        y = bcjr(x)
    graph.replay()
    assert torch.allclose(y, ref, rtol=1e-5, atol=1e-5)
