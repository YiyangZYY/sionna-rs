"""The LDPC decoding op at the boundary with the engine, and which path the
decoders take. The engine is replaced by a `Recorder` that notes each call and
then runs the real engine."""

import pytest
import torch
from conftest import gpu

from sionna_rs._ops.phy.fec import ldpc as ops
from sionna_rs.phy.fec.ldpc import LDPC5GDecoder, LDPC5GEncoder, LDPCBPDecoder

PCM = torch.tensor([[1, 1, 1, 0, 1, 0, 0], [1, 1, 0, 1, 0, 1, 0], [1, 0, 1, 1, 0, 0, 1]])


class Recorder:
    """Stands in for `_native.phy.fec.ldpc`."""

    def __init__(self, engine):
        self.engine, self.calls = engine, []

    def decode(self, *args):
        batch, num_cns, num_vns, num_edges, rule, num_iter, llr_max = args[6:13]
        self.calls.append((batch, num_vns, num_edges, rule, num_iter, llr_max, *args[13:]))
        self.engine.decode(*args)


@pytest.fixture
def engine(monkeypatch):
    recorder = Recorder(ops._ldpc)
    monkeypatch.setattr(ops, "_ldpc", recorder)
    return recorder


def test_the_engine_sees_the_graph_and_options(engine):
    LDPCBPDecoder(PCM, cn_update="minsum", num_iter=7, llr_max=15)(torch.randn(4, 7))
    assert engine.calls == [(4, 7, 12, "minsum", 7, 15.0, "float32", "cpu", 0, 0)]


def test_options_the_engine_lacks_decode_in_pytorch(engine):
    llr = torch.randn(4, 7)
    LDPCBPDecoder(PCM, cn_update="identity")(llr)
    LDPCBPDecoder(PCM, vn_update="identity")(llr)
    LDPCBPDecoder(PCM, c2v_callbacks=[lambda m, it: m])(llr)
    LDPCBPDecoder(PCM, cn_schedule=torch.tensor([[0], [1], [2]]))(llr)
    LDPCBPDecoder(PCM, cn_update=lambda m, mask, clip: m)(llr)
    LDPCBPDecoder(PCM, hard_out=False)(llr.requires_grad_())  # a gradient is needed
    assert engine.calls == []
    with torch.no_grad():
        LDPCBPDecoder(PCM)(llr)  # no gradient needed after all
    assert len(engine.calls) == 1


def test_the_5g_decoder_uses_the_engine(engine):
    enc = LDPC5GEncoder(100, 200)
    LDPC5GDecoder(enc)(torch.randn(3, 200))
    LDPC5GDecoder(enc, cn_schedule="layered")(torch.randn(3, 200))
    assert len(engine.calls) == 1  # layered decodes in PyTorch


def test_an_empty_batch_reaches_the_engine_harmlessly(engine):
    assert LDPCBPDecoder(PCM)(torch.zeros(0, 7)).shape == (0, 7)


def test_a_state_of_the_wrong_shape_is_refused():
    with pytest.raises(ValueError):
        ops.decode(torch.zeros(2, 7), torch.zeros(2, 5), torch.zeros(12), torch.zeros(12),
                   3, "minsum", 1, None)


@gpu
def test_a_gpu_decodes_in_pytorch(engine):
    LDPCBPDecoder(PCM, device="cuda")(torch.randn(4, 7, device="cuda"))
    assert engine.calls == []
