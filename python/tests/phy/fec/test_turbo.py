"""Tests for `phy/fec/turbo`, compared with Sionna 2.2.1 (`fixtures/phy/fec/turbo.npz`)."""

import pytest
import torch
from conftest import gpu, load, rel

from sionna_rs._ops.phy.fec import conv as conv_ops
from sionna_rs.phy.fec.turbo import (TurboDecoder, TurboEncoder, TurboTermination,
                                     polynomial_selector, puncture_mask, puncture_pattern)

F64 = dict(dtype=torch.float64)
CODES = (
    ("k4_r3_term", dict(constraint_length=4, rate=1 / 3, terminate=True)),
    ("k3_r2", dict(constraint_length=3, rate=1 / 2)),
    ("k4_r2_term", dict(constraint_length=4, rate=1 / 2, terminate=True)),
    ("k5_r3", dict(constraint_length=5, rate=1 / 3)),
)
NAMES = [name for name, _ in CODES]
KWARGS = dict(CODES)
NUM_ITER = 3


@pytest.fixture(scope="module")
def f():
    return load("phy/fec/turbo.npz")


@pytest.fixture(params=["engine", "reference"])
def path(request, monkeypatch):
    """Runs a test through the Rust engine and through the PyTorch reference."""
    if request.param == "reference":
        monkeypatch.setattr(conv_ops, "runs", lambda x: False)
    return request.param


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_encoder_and_decoder_match_sionna(f, name, device, path):
    t = lambda key: torch.from_numpy(f[f"{name}_{key}"]).to(device)  # noqa: E731
    encoder = TurboEncoder(**KWARGS[name], **F64, device=device)
    cw = encoder(t("bits"))
    assert rel(cw, f[f"{name}_cw"]) == 0
    assert (encoder.k, encoder.n) == (t("bits").shape[-1], cw.shape[-1])

    llr = t("llr").to(torch.float64)
    for algorithm in ("map", "log", "maxlog"):
        dec = TurboDecoder(encoder, num_iter=NUM_ITER, hard_out=False, algorithm=algorithm,
                           **F64, device=device)
        assert rel(dec(llr), f[f"{name}_{algorithm}"]) < 1e-10, algorithm
    hard = TurboDecoder(encoder, num_iter=NUM_ITER, **F64, device=device)(llr)
    assert rel(hard, f[f"{name}_hard"]) == 0


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("interleaver", ["3GPP", "random"])
def test_noiseless_decoding_is_exact(name, interleaver):
    g = torch.Generator().manual_seed(1)
    encoder = TurboEncoder(**KWARGS[name], interleaver_type=interleaver, **F64)
    bits = torch.randint(0, 2, (2, 3, 60), generator=g).to(torch.float64)
    cw = encoder(bits)
    assert cw.shape == (2, 3, encoder.n)
    assert encoder.coderate == pytest.approx(60 / encoder.n)
    assert torch.equal(TurboDecoder(encoder, num_iter=2, **F64)(10.0 * (2 * cw - 1)), bits)


def test_a_decoder_built_from_its_arguments_matches_one_from_the_encoder(f):
    encoder = TurboEncoder(**KWARGS["k4_r2_term"], **F64)
    llr = torch.from_numpy(f["k4_r2_term_llr"]).to(torch.float64)
    alone = TurboDecoder(constraint_length=4, rate=1 / 2, terminate=True, num_iter=NUM_ITER,
                         hard_out=False, **F64)
    assert rel(alone(llr), f["k4_r2_term_map"]) < 1e-10
    assert encoder.coderate == 1 / 2  # the design rate before the first call


def test_soft_output_keeps_gradients():
    encoder = TurboEncoder(constraint_length=4)
    llr = (2 * encoder(torch.randint(0, 2, (2, 40)).float()) - 1).requires_grad_()
    TurboDecoder(encoder, num_iter=2, hard_out=False)(llr).sum().backward()
    assert llr.grad is not None and llr.grad.abs().sum() > 0


def test_utils():
    assert polynomial_selector(4) == ("1011", "1101")
    assert puncture_mask(puncture_pattern(1 / 2, 1 / 2), 3).tolist() == [
        True, True, False, True, False, True, True, True, False]
    term = TurboTermination(4)
    assert term.get_num_term_syms() == 4
    t1, t2 = torch.ones(1, 6), torch.full((1, 6), 2.0)
    packed = term.termbits_conv2turbo(t1, t2)
    assert packed.shape == (1, 12)
    back = term.term_bits_turbo2conv(packed)
    assert torch.equal(back[0], t1) and torch.equal(back[1], t2)


def test_arguments_are_checked():
    with pytest.raises(ValueError, match="Constraint length"):
        TurboEncoder(constraint_length=7)
    with pytest.raises(ValueError, match="rate-1/2"):
        TurboEncoder(gen_poly=("101", "111", "111"))
    with pytest.raises(ValueError, match="coderate"):
        TurboEncoder(rate=2 / 3)
    with pytest.raises(ValueError, match="interleaver_type"):
        TurboEncoder(interleaver_type="spiral")
    with pytest.raises(ValueError, match="6144"):
        TurboEncoder()(torch.zeros(1, 6145))
    with pytest.raises(ValueError, match="multiple of 2"):
        TurboDecoder(constraint_length=3, rate=1 / 2)(torch.zeros(1, 61))
    with pytest.raises(ValueError, match="terminated"):
        TurboDecoder(constraint_length=4, terminate=True)(torch.zeros(1, 40))
