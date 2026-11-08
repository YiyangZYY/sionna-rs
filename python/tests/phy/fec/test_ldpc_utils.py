"""Tests for the LDPC decoder callbacks, compared with Sionna 2.2.1
(`fixtures/phy/fec/ldpc_utils.npz`)."""

import pytest
import torch
from conftest import gpu, load, rel

from sionna_rs.phy.fec.ldpc import (DecoderStatisticsCallback, EXITCallback, LDPCBPDecoder,
                                    WeightedBPCallback)
from sionna_rs.phy.fec.ldpc.decoding import edges

NUM_ITER = 6
DEVICES = ["cpu", pytest.param("cuda", marks=gpu)]


@pytest.fixture(scope="module")
def f():
    return load("phy/fec/ldpc_utils.npz")


@pytest.mark.parametrize("device", DEVICES)
def test_exit_and_statistics_callbacks_match_sionna(f, device):
    llr = torch.from_numpy(f["llr"]).to(torch.float64).to(device)
    exit_cb = EXITCallback(NUM_ITER, device=device)
    stats = DecoderStatisticsCallback(NUM_ITER, device=device)
    dec = LDPCBPDecoder(f["pcm"], num_iter=NUM_ITER, v2c_callbacks=[exit_cb],
                        c2v_callbacks=[stats], hard_out=False, device=device)
    dec(llr)
    dec(llr[:25])
    assert rel(exit_cb.mi, f["exit_mi"]) < 1e-13
    assert torch.equal(stats.num_samples.cpu(), torch.from_numpy(f["stats_num_samples"]))
    assert torch.equal(stats.num_decoded_cws.cpu(), torch.from_numpy(f["stats_decoded"]))
    assert rel(stats.success_rate, f["stats_success_rate"]) == 0
    assert rel(stats.avg_number_iterations, f["stats_avg_iter"]) == 0
    stats.reset_stats()
    assert stats.num_samples.sum() == 0 and stats.num_samples.device.type == device


def _ours(f, sionna_weights):
    """Weights in Sionna's edge order, reordered to ours (by variable node)."""
    cn, vn, _, _ = edges(f["pcm"])
    sionna_edge = {(c, v): e for e, (c, v) in enumerate(zip(f["edge_cn"], f["edge_vn"]))}
    order = torch.tensor([sionna_edge[(int(c), int(v))] for c, v in zip(cn, vn)])
    return torch.as_tensor(sionna_weights)[order]


@pytest.mark.parametrize("direction", ["v2c", "c2v"])
@pytest.mark.parametrize("device", DEVICES)
def test_weighted_bp_matches_sionna(f, direction, device):
    """In the c2v direction Sionna 2.2.1 gives each weight to another edge of
    the same check node; with the weights it applies, the outputs agree."""
    weights = _ours(f, f["weights"] if direction == "v2c" else f["c2v_applied"])
    callback = WeightedBPCallback(len(weights), pcm=f["pcm"], dtype=torch.float64,
                                  device=device)
    with torch.no_grad():
        callback.weights.copy_(weights)
    dec = LDPCBPDecoder(f["pcm"], num_iter=NUM_ITER, hard_out=False, device=device,
                        **{f"{direction}_callbacks": [callback]})
    llr = torch.from_numpy(f["llr"]).to(torch.float64).to(device)
    assert rel(dec(llr), f[f"weighted_{direction}"]) < 1e-12


def test_one_weight_per_edge_in_both_views(f):
    """An edge's weight scales its message alike in the per-VN and per-CN views."""
    pcm = f["pcm"]
    cn, vn, num_cns, num_vns = edges(pcm)
    callback = WeightedBPCallback(len(cn), pcm=pcm, dtype=torch.float64)
    with torch.no_grad():
        callback.weights.copy_(torch.arange(1, len(cn) + 1, dtype=torch.float64))
    dec = LDPCBPDecoder(pcm)
    ones = torch.ones(1, len(cn), dtype=torch.float64)
    for node in ("vn", "cn"):
        view = dec._gather(ones, node)
        weighted = dec._scatter(callback(view), node)
        assert torch.equal(weighted, callback.weights[None])


def test_weights_train():
    pcm = load("phy/fec/ldpc_utils.npz")["pcm"]
    num_edges = int(pcm.sum())
    callback = WeightedBPCallback(num_edges, pcm=pcm)
    dec = LDPCBPDecoder(pcm, num_iter=3, c2v_callbacks=[callback], hard_out=False)
    llr = -2.0 + torch.randn(8, pcm.shape[1])
    dec(llr).sum().backward()
    assert callback.weights.grad is not None and callback.weights.grad.abs().sum() > 0
    # Flat [batch, num_edges] messages take the weights directly.
    flat = torch.ones(2, num_edges)
    assert torch.equal(callback(flat), flat * callback.weights)
    # A view it does not know is returned unchanged.
    odd = torch.ones(2, 3, 4)
    assert callback(odd) is odd
    with pytest.raises(ValueError, match="edges"):
        WeightedBPCallback(num_edges + 1, pcm=pcm)
