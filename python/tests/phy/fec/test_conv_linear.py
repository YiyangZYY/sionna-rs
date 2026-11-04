"""Tests for `phy/fec/coding`, `LinearEncoder` and the convolutional codes.

Compared with Sionna 2.2.1 (`fixtures/phy/fec/conv_linear.npz`).
"""

import numpy as np
import pytest
import torch
from conftest import gpu, load, rel

from sionna_rs._ops.phy.fec import conv as conv_ops
from sionna_rs.phy.fec.coding import (
    alist2mat,
    generate_reg_ldpc,
    gm2pcm,
    load_alist,
    load_parity_check_examples,
    make_systematic,
    pcm2gm,
    verify_gm_pcm,
)
from sionna_rs.phy.fec.conv import BCJRDecoder, ConvEncoder, Trellis, ViterbiDecoder
from sionna_rs.phy.fec.conv.utils import resolve_gen_poly
from sionna_rs.phy.fec.linear import LinearEncoder

F64 = dict(dtype=torch.float64)
TABLES = ("to_nodes", "from_nodes", "op_mat", "ip_by_tonode", "op_by_tonode", "op_by_fromnode")
CODES = (
    ("ff_r2_k3", dict(rate=1 / 2, constraint_length=3)),
    ("ff_r3_k5_term", dict(rate=1 / 3, constraint_length=5, terminate=True)),
    ("rsc_k4_term", dict(gen_poly=("1011", "1101"), rsc=True, terminate=True)),
    ("rsc_k3", dict(gen_poly=("111", "101"), rsc=True)),
)
NAMES = [name for name, _ in CODES]
KWARGS = dict(CODES)


@pytest.fixture(scope="module")
def f():
    return load("phy/fec/conv_linear.npz")


@pytest.fixture(params=["engine", "reference"])
def path(request, monkeypatch):
    """Runs a test through the Rust engine and through the PyTorch reference."""
    if request.param == "reference":
        monkeypatch.setattr(conv_ops, "runs", lambda x: False)
    return request.param


# ---------------------------------------------------------------------------
# Code construction and the linear encoder


def test_systematic_forms_and_conversions_match_sionna(f):
    for pcm_id in (0, 1, 3):
        pcm, k, n, rate = load_parity_check_examples(pcm_id)
        assert np.array_equal(pcm, f[f"pcm_{pcm_id}"])
        assert rate == k / n
        assert np.array_equal(make_systematic(pcm, is_pcm=True)[0], f[f"pcm_{pcm_id}_systematic"])
        gm = pcm2gm(pcm)
        assert np.array_equal(gm, f[f"pcm_{pcm_id}_gm"])
        assert np.array_equal(gm2pcm(gm), f[f"pcm_{pcm_id}_gm_pcm"])
        assert verify_gm_pcm(gm, pcm)


def test_alist_round_trip(f, tmp_path):
    h = f["alist_pcm"].astype(int)
    m, n = h.shape
    vn = [[int(r) + 1 for r in np.nonzero(h[:, v])[0]] for v in range(n)]
    cn = [[int(v) + 1 for v in np.nonzero(h[c])[0]] for c in range(m)]
    lines = ([[n, m], [max(map(len, vn)), max(map(len, cn))], [len(x) for x in vn],
              [len(x) for x in cn]] + vn + cn)
    path = tmp_path / "hamming.alist"
    path.write_text("\n".join(" ".join(map(str, line)) for line in lines))
    pcm, k, n_out, _ = alist2mat(load_alist(str(path)), verbose=False)
    assert np.array_equal(pcm, h) and (k, n_out) == (4, 7)
    with pytest.warns(UserWarning, match="CN perspective"):
        assert np.array_equal(alist2mat(lines[:4 + n], verbose=False)[0], h)


def test_regular_ldpc_generation():
    pcm, k, n, rate = generate_reg_ldpc(3, 6, 100, verbose=False, seed=1)
    assert pcm.shape == (n - k, n) and rate == 0.5
    assert (pcm.sum(axis=0) == 3).all() and (pcm.sum(axis=1) == 6).all()
    again, *_ = generate_reg_ldpc(3, 6, 100, verbose=False, seed=1)
    assert np.array_equal(pcm, again)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_linear_encoder_matches_sionna(f, device):
    bits = torch.from_numpy(f["linear_bits"]).to(device)
    encoder = LinearEncoder(f["pcm_1_gm"], **F64, device=device)
    assert (encoder.k, encoder.n) == (45, 63)
    assert rel(encoder(bits), f["linear_cw_gm"]) == 0
    assert rel(LinearEncoder(f["pcm_1"], is_pcm=True, **F64)(bits.cpu()), f["linear_cw_pcm"]) == 0
    with pytest.raises(ValueError, match="binary"):
        LinearEncoder(np.array([[0, 2], [1, 0]]))


# ---------------------------------------------------------------------------
# Convolutional codes


@pytest.mark.parametrize("name", NAMES)
def test_trellis_matches_sionna(f, name):
    kwargs = KWARGS[name]
    gen_poly = resolve_gen_poly(kwargs.get("gen_poly"), kwargs.get("rate"),
                                kwargs.get("constraint_length"))
    trellis = Trellis(gen_poly, rsc=kwargs.get("rsc", False))
    for table in TABLES:
        assert np.array_equal(getattr(trellis, table).numpy(), f[f"{name}_trellis_{table}"]), table


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_encoder_and_decoders_match_sionna(f, name, device, path):
    t = lambda key: torch.from_numpy(f[f"{name}_{key}"]).to(device)  # noqa: E731
    encoder = ConvEncoder(**KWARGS[name], **F64, device=device)
    cw = encoder(t("bits"))
    assert rel(cw, f[f"{name}_cw"]) == 0
    assert encoder.n == cw.shape[-1]

    llr = t("llr")
    assert rel(ViterbiDecoder(encoder=encoder, **F64)(llr), f[f"{name}_viterbi_soft"]) == 0
    hard = (llr > 0).to(torch.float64)
    assert rel(ViterbiDecoder(encoder=encoder, method="hard", **F64)(hard),
               f[f"{name}_viterbi_hard"]) == 0
    for algorithm in ("map", "log", "maxlog"):
        soft = BCJRDecoder(encoder=encoder, hard_out=False, algorithm=algorithm, **F64)
        assert rel(soft(llr), f[f"{name}_bcjr_{algorithm}"]) < 1e-11, algorithm
        assert rel(soft(llr, llr_a=t("llr_a")), f[f"{name}_bcjr_{algorithm}_apriori"]) < 1e-11
    assert rel(BCJRDecoder(encoder=encoder, **F64)(llr), f[f"{name}_bcjr_hard"]) == 0


@pytest.mark.parametrize("name", NAMES)
def test_viterbi_returns_the_codeword_of_its_path(f, name, path):
    """`return_info_bits=False` gives the re-encoded decoded bits (Sionna 2.2.1 fails here)."""
    encoder = ConvEncoder(**KWARGS[name], **F64)
    llr = torch.from_numpy(f[f"{name}_llr"])
    info = ViterbiDecoder(encoder=encoder, **F64)(llr)
    cw = ViterbiDecoder(encoder=encoder, return_info_bits=False, **F64)(llr)
    assert torch.equal(cw, encoder(info))


@pytest.mark.parametrize("name", NAMES)
def test_noiseless_decoding_is_exact(name, path):
    g = torch.Generator().manual_seed(4)
    encoder = ConvEncoder(**KWARGS[name], **F64)
    bits = torch.randint(0, 2, (3, 2, 40), generator=g).to(torch.float64)
    llr = 20.0 * (2 * encoder(bits) - 1)
    assert torch.equal(ViterbiDecoder(encoder=encoder, **F64)(llr), bits)
    for algorithm in ("map", "log", "maxlog"):
        assert torch.equal(BCJRDecoder(encoder=encoder, algorithm=algorithm, **F64)(llr), bits)
    expected_rate = 40 / encoder.n if encoder.terminate else 1 / len(encoder.gen_poly)
    assert encoder.coderate == pytest.approx(expected_rate, rel=1e-15)


def test_conv_arguments_are_checked():
    with pytest.raises(ValueError, match="Constraint length"):
        ConvEncoder(rate=1 / 2, constraint_length=9)
    with pytest.raises(ValueError, match="binary string"):
        ConvEncoder(gen_poly=("102", "111"))
    with pytest.raises(ValueError, match="method"):
        ViterbiDecoder(method="fuzzy")
    with pytest.raises(ValueError, match="algorithm"):
        BCJRDecoder(algorithm="sum-product")
    with pytest.raises(ValueError, match="divisible"):
        ViterbiDecoder()(torch.zeros(2, 7))
