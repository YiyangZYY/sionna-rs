"""`LDPCBPDecoder` and `LDPC5GDecoder` against Sionna 2.2.1."""

import pytest
import torch
from conftest import gpu, load, rel

from sionna_rs.phy.fec.ldpc import LDPC5GDecoder, LDPC5GEncoder, LDPCBPDecoder

BP = load("phy/fec/ldpc/bp_decoder.npz")
PCM, LLR = torch.from_numpy(BP["pcm"]), torch.from_numpy(BP["llr"])
FIVE_G = load("phy/fec/ldpc/decoder_5g.npz")


def bp(**kwargs):
    return LDPCBPDecoder(PCM, **kwargs)


@pytest.mark.parametrize("cn", ["boxplus-phi", "boxplus", "minsum", "offset-minsum", "identity"])
def test_check_node_rules_match_sionna(cn):
    assert rel(bp(cn_update=cn, hard_out=False, num_iter=6)(LLR), BP[f"{cn}/soft/x"]) < 1e-12


def test_options_match_sionna():
    assert torch.equal(bp(num_iter=6)(LLR), torch.from_numpy(BP["phi/hard/x"]))
    assert rel(bp(hard_out=False, num_iter=6, llr_max=None)(LLR), BP["phi/noclip/x"]) < 1e-12
    assert rel(bp(hard_out=False, num_iter=0)(LLR), BP["phi/zero_iter/x"]) == 0


def test_callbacks_match_sionna():
    dec = bp(cn_update="minsum", hard_out=False, num_iter=4,
             v2c_callbacks=[lambda m, it, x: 0.8 * m],
             c2v_callbacks=[lambda m, it: m * (1 + 0.1 * it)])
    assert rel(dec(LLR), BP["minsum/callbacks/x"]) < 1e-12


def test_a_schedule_matches_sionna():
    schedule = torch.stack([torch.arange(0, 25), torch.arange(25, 50)])
    assert rel(bp(hard_out=False, num_iter=3, cn_schedule=schedule)(LLR), BP["phi/schedule/x"]) < 1e-12


def _to_sionna_order(state):
    """Our edges are ordered by variable node, then check node; Sionna's by
    variable node in an order of its own. Match them by (check, variable)."""
    ours = {(c, v): i for i, (c, v) in enumerate(zip(*_our_edges()))}
    order = [ours[(c, v)] for c, v in zip(BP["edge_cn"].tolist(), BP["edge_vn"].tolist())]
    return state[:, order]


def _our_edges():
    cn, vn = torch.nonzero(PCM.T, as_tuple=True)  # sorted by variable node, then check node
    return vn.tolist(), cn.tolist()


def test_state_matches_sionna_and_decoding_resumes():
    x, state = bp(hard_out=False, num_iter=3, return_state=True)(LLR)
    assert rel(x, BP["phi/state/x"]) < 1e-12
    assert rel(_to_sionna_order(state), BP["phi/state/state"]) < 1e-12
    x, state = bp(hard_out=False, num_iter=2, return_state=True)(LLR, msg_v2c=state)
    assert rel(x, BP["phi/resume/x"]) < 1e-12
    assert rel(_to_sionna_order(state), BP["phi/resume/state"]) < 1e-12


@pytest.mark.parametrize("cn", ["boxplus-phi", "minsum"])
def test_gradients_match_sionna(cn):
    llr = LLR.clone().requires_grad_()
    x = bp(cn_update=cn, hard_out=False, num_iter=4)(llr)
    (x * torch.linspace(-1, 1, x.numel(), dtype=x.dtype).reshape(x.shape)).sum().backward()
    assert rel(llr.grad, BP[f"{cn}/grad"]) < 1e-10


# ---------------------------------------------------------------------------
# 5G

CASES_5G = [
    ("k100_n200", 100, 200, None, {}),
    ("k100_n200_cw", 100, 200, None, {"return_infobits": False}),
    ("k100_n200_qam16", 100, 200, 4, {"return_infobits": False}),
    ("k300_n500_layered", 300, 500, None, {"cn_schedule": "layered"}),
    ("k300_n500_noprune", 300, 500, None, {"prune_pcm": False}),
    ("k1000_n1200_minsum", 1000, 1200, None, {"cn_update": "minsum"}),
    ("k500_n1000_state", 500, 1000, None, {"return_state": True, "num_iter": 3}),
]


@pytest.mark.parametrize("name,k,n,nbps,options", CASES_5G, ids=[c[0] for c in CASES_5G])
def test_5g_matches_sionna(name, k, n, nbps, options):
    enc = LDPC5GEncoder(k, n, num_bits_per_symbol=nbps)
    dec = LDPC5GDecoder(enc, **({"hard_out": False, "num_iter": 8} | options))
    out = dec(torch.from_numpy(FIVE_G[f"{name}/llr"]))
    x = out[0] if isinstance(out, tuple) else out
    # Each node sums its messages in its own edge order, which differs from
    # Sionna's; over 8 iterations the rounding grows to about 1e-9.
    assert rel(x, FIVE_G[f"{name}/x"]) < 1e-8
    if isinstance(out, tuple):
        assert out[1].shape == FIVE_G[f"{name}/state"].shape


def test_harq_matches_sionna():
    dec = LDPC5GDecoder(LDPC5GEncoder(200, 300), hard_out=False, num_iter=8, harq_mode=True)
    x = dec(torch.from_numpy(FIVE_G["harq/llr"]), rv=[0, 2])
    assert rel(x, FIVE_G["harq/x"]) < 1e-8


@pytest.mark.parametrize("k,n", [(100, 200), (1000, 1500)])
def test_5g_decodes_clean_codewords(k, n):
    enc = LDPC5GEncoder(k, n)
    u = torch.randint(0, 2, (8, k)).float()
    llr = 10 * (2 * enc(u) - 1)
    assert torch.equal(LDPC5GDecoder(enc, num_iter=5)(llr), u)


def test_pruning_changes_only_rounding():
    # In double precision; in single, the clamping inside the check-node
    # rules lets the pruned nodes pass tiny messages (see `prune_pcm`).
    enc = LDPC5GEncoder(300, 500)
    u = torch.randint(0, 2, (4, 300), dtype=torch.float64)
    llr = 3 * (2 * enc(u) - 1) + torch.randn(4, 500, dtype=torch.float64)
    a = LDPC5GDecoder(enc, hard_out=False, num_iter=5)
    b = LDPC5GDecoder(enc, hard_out=False, num_iter=5, prune_pcm=False)
    assert a.num_pruned > 0
    assert torch.allclose(a(llr), b(llr), atol=1e-8)


@gpu
def test_5g_on_a_gpu():
    enc = LDPC5GEncoder(500, 1000, num_bits_per_symbol=4)
    u = torch.randint(0, 2, (16, 500)).float()
    llr = 4 * (2 * enc(u) - 1) + torch.randn(16, 1000)
    dec = LDPC5GDecoder(enc, hard_out=False, num_iter=10)
    cpu = dec(llr)
    gpu_out = LDPC5GDecoder(LDPC5GEncoder(500, 1000, num_bits_per_symbol=4, device="cuda"),
                            hard_out=False, num_iter=10, device="cuda")(llr.cuda())
    assert rel(gpu_out, cpu.numpy()) < 1e-4


# ---------------------------------------------------------------------------
# The Rust engine against the PyTorch path

def _pytorch(**kwargs):
    """Forces the PyTorch path: a callback that changes nothing."""
    return {"c2v_callbacks": [lambda m, it: m]} | kwargs


@pytest.mark.parametrize("cn", ["boxplus-phi", "boxplus", "minsum", "offset-minsum"])
@pytest.mark.parametrize("llr_max", [20.0, None])
def test_engine_and_pytorch_agree(cn, llr_max):
    options = {"cn_update": cn, "hard_out": False, "num_iter": 6, "llr_max": llr_max,
               "return_state": True}
    x, state = bp(**options)(LLR)
    x_pt, state_pt = bp(**_pytorch(**options))(LLR)
    assert rel(x, x_pt.numpy()) < 1e-12
    assert rel(state, state_pt.numpy()) < 1e-12
    resumed = bp(**options)(LLR, num_iter=2, msg_v2c=state)
    resumed_pt = bp(**_pytorch(**options))(LLR, num_iter=2, msg_v2c=state)
    assert rel(resumed[0], resumed_pt[0].numpy()) < 1e-12


@pytest.mark.parametrize("cn", ["boxplus-phi", "minsum"])
def test_engine_and_pytorch_agree_on_5g(cn):
    enc = LDPC5GEncoder(1000, 1500, num_bits_per_symbol=4)
    u = torch.randint(0, 2, (6, 1000), dtype=torch.float64)
    llr = 2 * (2 * enc(u) - 1) + 2 * torch.randn(6, 1500, dtype=torch.float64)
    options = {"cn_update": cn, "hard_out": False, "num_iter": 10, "return_infobits": False}
    a = LDPC5GDecoder(enc, **options)(llr)
    b = LDPC5GDecoder(enc, **_pytorch(**options))(llr)
    assert rel(a, b.numpy()) < 1e-9  # rounding grows over the iterations


def test_engine_in_single_precision_computes_in_double():
    # The engine widens float32 to float64, so its result is the double one,
    # rounded; PyTorch's float32 path drifts further from it.
    x32 = bp(hard_out=False, num_iter=6)(LLR.float())
    x64 = bp(hard_out=False, num_iter=6)(LLR.float().double())
    assert torch.equal(x32, x64.float())


# ---------------------------------------------------------------------------
# The kernels against the reference version, and the operation contract

@gpu
@pytest.mark.parametrize("cn", ["boxplus-phi", "boxplus", "minsum", "offset-minsum"])
@pytest.mark.parametrize("llr_max", [20.0, None])
def test_gpu_matches_the_reference(cn, llr_max):
    # The kernels run in float32 where the CPU engine widens to float64, so
    # they agree to single precision, not bit for bit.
    options = {"cn_update": cn, "hard_out": False, "num_iter": 8, "llr_max": llr_max,
               "return_state": True}
    llr = LLR.float()
    x_ref, state_ref = bp(**options)(llr)
    x, state = LDPCBPDecoder(PCM, device="cuda", **options)(llr.cuda())
    assert rel(x, x_ref.numpy()) < 1e-4
    assert rel(state, state_ref.numpy()) < 1e-4


@gpu
def test_gpu_resumes_from_a_state():
    options = {"hard_out": False, "num_iter": 3, "return_state": True}
    llr = LLR.float()
    _, state = bp(**options)(llr)
    x_ref, state_ref = bp(**options)(llr, num_iter=2, msg_v2c=state)
    dec = LDPCBPDecoder(PCM, device="cuda", **options)
    x, state_out = dec(llr.cuda(), num_iter=2, msg_v2c=state.cuda())
    assert rel(x, x_ref.numpy()) < 1e-4
    assert rel(state_out, state_ref.numpy()) < 1e-4


@gpu
@pytest.mark.parametrize("batch", [1, 7, 64, 100])
def test_gpu_decodes_any_batch_size(batch):
    # The kernels work in blocks of 64 codewords; the padding is dropped.
    torch.manual_seed(batch)
    llr = torch.randn(batch, PCM.shape[1])
    x_ref = bp(hard_out=False, num_iter=5)(llr)
    x = LDPCBPDecoder(PCM, hard_out=False, num_iter=5, device="cuda")(llr.cuda())
    assert rel(x, x_ref.numpy()) < 1e-4


@gpu
def test_a_gpu_code_with_degrees_over_64_decodes_in_pytorch():
    # A check node of degree 65 does not fit the kernels' tiles, so the GPU
    # takes the PyTorch path and must still agree with the CPU.
    pcm = torch.zeros(2, 70)
    pcm[0, :65], pcm[1, 60:] = 1, 1
    llr = torch.randn(4, 70)
    options = {"hard_out": False, "num_iter": 4}
    expected = LDPCBPDecoder(pcm, **options)(llr)
    got = LDPCBPDecoder(pcm, device="cuda", **options)(llr.cuda())
    assert rel(got, expected.numpy()) < 1e-4


@gpu
def test_cuda_graph_capture_and_replay():
    dec = LDPCBPDecoder(PCM, hard_out=False, num_iter=4, device="cuda")
    llr = torch.randn(64, PCM.shape[1], device="cuda")
    dec(llr)  # load the kernels before capturing
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        x = dec(llr)
    llr.copy_(torch.randn_like(llr))
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(x, dec(llr))
