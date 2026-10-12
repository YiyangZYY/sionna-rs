"""The polar decoding ops at the boundary with the engine, and which path the
decoders take. The engine is replaced by a `Recorder` that notes each call and
then runs the real engine."""

import numpy as np
import pytest
import torch
from conftest import gpu

from sionna_rs._ops.phy.fec import polar as ops
from sionna_rs.phy.fec.polar import (Polar5GDecoder, Polar5GEncoder, PolarBPDecoder,
                                     PolarSCDecoder, PolarSCLDecoder)

FROZEN = np.array([0, 1, 2, 4, 8, 3, 5, 6])  # a (16, 8) code


class Recorder:
    """Stands in for `_native.phy.fec.polar`."""

    def __init__(self, engine):
        self.engine, self.calls = engine, []

    def __getattr__(self, name):
        def call(*args):
            # The operation, then everything after the pointers (and tape_len/work).
            pointers = {"decode_sc": 4, "decode_scl": 7, "decode_bp": 4}[name]
            self.calls.append((name, *args[pointers:]))
            getattr(self.engine, name)(*args)
        return call


@pytest.fixture
def engine(monkeypatch):
    recorder = Recorder(ops._polar)
    monkeypatch.setattr(ops, "_polar", recorder)
    return recorder


def test_the_engine_sees_the_sizes_and_options(engine):
    llr = torch.randn(4, 16)
    PolarSCDecoder(FROZEN, 16)(llr)
    PolarSCLDecoder(FROZEN, 16, list_size=4)(llr)
    PolarBPDecoder(FROZEN, 16, num_iter=7)(llr.double())
    device = ("cpu", 0, 0)
    assert engine.calls == [
        ("decode_sc", 4, 16, 30.0, "float32", *device),
        ("decode_scl", 4, 16, 4, 30.0, "float32", *device),
        ("decode_bp", 4, 16, 7, 19.3, "float64", *device),
    ]


def test_the_frozen_mask_marks_the_frozen_positions():
    mask = ops.frozen_mask(FROZEN, 16)
    assert mask.dtype == torch.uint8
    assert mask.nonzero().flatten().tolist() == sorted(FROZEN.tolist())


def test_batch_dimensions_are_flattened_and_restored(engine):
    u = PolarSCLDecoder(FROZEN, 16, list_size=2)(torch.randn(2, 3, 16))
    assert u.shape == (2, 3, 8)
    assert engine.calls[0][1] == 6


def test_a_gradient_through_bp_decodes_in_pytorch(engine):
    llr = torch.randn(4, 16, requires_grad=True)
    PolarBPDecoder(FROZEN, 16, hard_out=False)(llr).sum().backward()
    assert engine.calls == [] and llr.grad is not None
    PolarBPDecoder(FROZEN, 16, hard_out=True)(llr)  # hard decisions need none
    with torch.no_grad():
        PolarBPDecoder(FROZEN, 16, hard_out=False)(llr)
    assert len(engine.calls) == 2


def test_hard_decoders_take_inputs_that_require_gradients(engine):
    llr = torch.randn(4, 16, requires_grad=True)
    PolarSCDecoder(FROZEN, 16)(llr)
    PolarSCLDecoder(FROZEN, 16)(llr)
    assert len(engine.calls) == 2


@pytest.mark.filterwarnings("ignore:5G Polar codes use an integrated CRC")
def test_the_5g_decoders_use_the_engine(engine):
    enc = Polar5GEncoder(40, 100)
    for dec_type in ["SC", "SCL", "BP"]:
        Polar5GDecoder(enc, dec_type=dec_type)(torch.randn(3, 100))
    assert [c[0] for c in engine.calls] == ["decode_sc", "decode_scl", "decode_bp"]


def test_an_empty_batch_never_reaches_the_engine(engine):
    assert PolarSCDecoder(FROZEN, 16)(torch.zeros(0, 16)).shape == (0, 8)
    assert PolarSCLDecoder(FROZEN, 16)(torch.zeros(0, 16)).shape == (0, 8)
    assert PolarBPDecoder(FROZEN, 16)(torch.zeros(0, 16)).shape == (0, 8)
    assert engine.calls == []


def test_bad_inputs_are_refused():
    mask = ops.frozen_mask(FROZEN, 16)
    with pytest.raises(ValueError):
        ops.decode_sc(torch.zeros(2, 8), mask, 30.0)  # mask for another length
    with pytest.raises(ValueError):
        ops.decode_bp(torch.zeros(2, 16), mask.bool(), 1, 19.3)
    with pytest.raises(ValueError):
        ops.decode_scl(torch.zeros(2, 16), mask, 0, 30.0)


@gpu
def test_a_gpu_reaches_the_engine_with_padded_batch(engine):
    llr = torch.randn(4, 16, device="cuda")
    PolarSCDecoder(FROZEN, 16, device="cuda")(llr)
    PolarSCLDecoder(FROZEN, 16, list_size=4, device="cuda")(llr)
    PolarBPDecoder(FROZEN, 16, num_iter=5, device="cuda")(llr)
    stream = torch.cuda.current_stream().cuda_stream
    assert engine.calls == [
        ("decode_sc", 64, 16, 30.0, "float32", "cuda", 0, stream),
        ("decode_scl", 64, 16, 4, 30.0, "float32", "cuda", 0, stream),
        ("decode_bp", 64, 16, 5, 19.3, "float32", "cuda", 0, stream),
    ]


@gpu
def test_double_precision_and_large_list_on_gpu_decode_in_pytorch(engine):
    llr = torch.randn(4, 16, device="cuda")
    PolarSCDecoder(FROZEN, 16, device="cuda")(llr.double())
    PolarSCLDecoder(FROZEN, 16, list_size=64, device="cuda")(llr)
    assert engine.calls == []

