"""The demapper's custom ops, at the boundary with the engine.

The engine is replaced by a `Recorder`, a hand-written stand-in that notes what
each call passes, then runs the real CPU engine on the same buffers. With
`block_rows` set to 64 as on a GPU, this runs the GPU path's padding and
slicing on any machine: the results must not change.
"""

import pytest
import torch

from sionna_rs._ops import launch
from sionna_rs._ops.phy import mapping as ops
from sionna_rs.phy.mapping import qam


class Recorder:
    """Stands in for `_native.phy.mapping`."""

    def __init__(self, engine):
        self.engine, self.calls = engine, []

    def demap(self, llr, y, no, points, n, k, maxlog, *device):
        self.calls.append(("demap", n, k, maxlog, *device))
        self.engine.demap(llr, y, no, points, n, k, maxlog, *device)

    def demap_grad(self, grad_y, grad_no, grad_llr, y, no, points, n, k, maxlog, *device):
        self.calls.append(("demap_grad", n, k, maxlog, *device))
        self.engine.demap_grad(grad_y, grad_no, grad_llr, y, no, points, n, k, maxlog, *device)


@pytest.fixture
def engine(monkeypatch):
    recorder = Recorder(ops._mapping)
    monkeypatch.setattr(ops, "_mapping", recorder)
    return recorder


def inputs(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    y = torch.randn(n, dtype=torch.complex64, generator=g)
    no = 0.1 + torch.rand(n, generator=g)
    return y, no, qam(4)


def llr_and_grads(y, no, points, maxlog):
    y, no = y.clone().requires_grad_(), no.clone().requires_grad_()
    llr = ops.demap(y, no, points, maxlog)
    llr.backward(torch.linspace(-1, 1, llr.numel()).reshape(llr.shape))
    return llr.detach(), y.grad, no.grad


@pytest.mark.parametrize("maxlog", [False, True])
def test_padding_to_whole_blocks_changes_nothing(engine, monkeypatch, maxlog):
    y, no, points = inputs(100)
    expected = llr_and_grads(y, no, points, maxlog)

    monkeypatch.setattr(launch, "block_rows", lambda t: 64)
    engine.calls.clear()
    got = llr_and_grads(y, no, points, maxlog)

    assert engine.calls == [("demap", 128, 4, maxlog, "float32", "cpu", 0, 0),
                            ("demap_grad", 128, 4, maxlog, "float32", "cpu", 0, 0)]
    for g, e in zip(got, expected):
        assert torch.equal(g, e)


def test_the_engine_sees_flat_symbols(engine):
    y, no, points = inputs(12)
    llr = ops.demap(y.reshape(3, 4), no.reshape(3, 4), points, False)
    assert llr.shape == (3, 16)
    assert engine.calls == [("demap", 12, 4, False, "float32", "cpu", 0, 0)]


def test_no_symbols_never_reach_the_engine(engine):
    y, no, points = inputs(0)
    assert ops.demap(y, no, points, False).shape == (0,)
    assert engine.calls == []


def test_bad_inputs_are_refused_before_the_engine(engine):
    y, no, points = inputs(4)
    with pytest.raises(TypeError, match="same precision"):
        ops.demap(y, no.double(), points, False)
    with pytest.raises(TypeError, match="complex"):
        ops.demap(y.real, no, points, False)
    with pytest.raises(ValueError, match="2\\*\\*k points"):
        ops.demap(y, no, points[:12], False)
    assert engine.calls == []


# ---------------------------------------------------------------------------
# Which path the Demapper takes


def test_runs_on_cpu_for_up_to_16_bits():
    y = torch.zeros(1, dtype=torch.complex64)
    assert ops.runs(y, torch.zeros(2**16, dtype=torch.complex64))
    assert not ops.runs(y, torch.zeros(2**17, dtype=torch.complex64))


def test_the_demapper_uses_the_engine_only_without_priors_or_trained_points(engine):
    from sionna_rs.phy.mapping import Constellation, Demapper

    y = torch.randn(10, dtype=torch.complex64)
    Demapper("app", "qam", 4)(y, 0.1)
    assert len(engine.calls) == 1

    Demapper("app", "qam", 4)(y, 0.1, prior=torch.zeros(4))
    points = torch.nn.Parameter(qam(4))
    trained = Demapper("app", constellation=Constellation("custom", 4, points=points))
    trained(y, 0.1)
    assert len(engine.calls) == 1  # neither reached the engine

    with torch.no_grad():  # no gradient to the points needed: the engine again
        trained(y, 0.1)
    assert len(engine.calls) == 2
