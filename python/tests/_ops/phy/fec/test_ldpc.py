"""The LDPC decoding op at the boundary with the engine, and which path the
decoders take. The engine is replaced by a `Recorder` that notes each call and
then runs the real engine. With `block_rows` set to 64 as on a GPU, the GPU
path's padding and slicing run on any machine: the results must not change."""

import pytest
import torch
from conftest import gpu

from sionna_rs._ops import launch
from sionna_rs._ops.phy.fec import ldpc as ops
from sionna_rs.phy.fec.ldpc import LDPC5GDecoder, LDPC5GEncoder, LDPCBPDecoder

PCM = torch.tensor([[1, 1, 1, 0, 1, 0, 0], [1, 1, 0, 1, 0, 1, 0], [1, 0, 1, 1, 0, 0, 1]])


class Recorder:
    """Stands in for `_native.phy.fec.ldpc`."""

    def __init__(self, engine):
        self.engine, self.calls = engine, []

    def decode(self, *args):
        # The sizes and options, from the batch to llr_max, then the device.
        self.calls.append(tuple(args[7:]))
        self.engine.decode(*args)


@pytest.fixture
def engine(monkeypatch):
    recorder = Recorder(ops._ldpc)
    monkeypatch.setattr(ops, "_ldpc", recorder)
    return recorder


def test_the_engine_sees_the_graph_and_options(engine):
    LDPCBPDecoder(PCM, cn_update="minsum", num_iter=7, llr_max=15)(torch.randn(4, 7))
    # batch, num_cns, num_vns, num_edges, the table widths, the row lengths,
    # then the options and the device.
    assert engine.calls == [(4, 3, 7, 12, 4, 3, 7, 12, "minsum", 7, 15.0,
                             "float32", "cpu", 0, 0)]


def test_padding_to_whole_blocks_changes_nothing(engine, monkeypatch):
    llr = torch.randn(100, 7)
    dec = LDPCBPDecoder(PCM, hard_out=False, num_iter=4, return_state=True)
    expected = dec(llr)

    monkeypatch.setattr(launch, "block_rows", lambda t: 64)
    engine.calls.clear()
    got = dec(llr)

    # 128 codewords, tables 4 wide (a power of two), rows 16 long.
    assert engine.calls == [(128, 3, 7, 12, 4, 4, 16, 16, "boxplus-phi", 4, 20.0,
                             "float32", "cpu", 0, 0)]
    for g, e in zip(got, expected):
        assert torch.equal(g, e)


def test_a_resumed_state_survives_the_padding(engine, monkeypatch):
    llr = torch.randn(3, 7)
    dec = LDPCBPDecoder(PCM, hard_out=False, num_iter=2, return_state=True)
    _, state = dec(llr)
    expected = dec(llr, msg_v2c=state)

    monkeypatch.setattr(launch, "block_rows", lambda t: 64)
    got = dec(llr, msg_v2c=state)
    for g, e in zip(got, expected):
        assert torch.equal(g, e)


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
def test_a_gpu_reaches_the_engine_with_padded_sizes(engine):
    LDPCBPDecoder(PCM, device="cuda")(torch.randn(4, 7, device="cuda"))
    assert engine.calls == [(64, 3, 7, 12, 4, 4, 16, 16, "boxplus-phi", 20, 20.0,
                             "float32", "cuda", 0, torch.cuda.current_stream().cuda_stream)]


@gpu
def test_a_double_precision_gpu_tensor_decodes_in_pytorch(engine):
    LDPCBPDecoder(PCM, device="cuda")(torch.randn(4, 7, device="cuda", dtype=torch.float64))
    assert engine.calls == []
