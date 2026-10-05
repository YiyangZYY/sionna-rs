"""Test vectors for `phy/fec/ldpc`, from Sionna 2.2.1's
`sionna/phy/fec/ldpc/encoding.py` and `decoding.py`.

Writes these files to `fixtures/phy/fec/ldpc/`:
- `encoder.npz`: information bits and `LDPC5GEncoder` codewords for a range of
  (k, n), both base graphs, the output interleaver and redundancy versions,
  with the code parameters (z, k_ldpc, n_ldpc, base graph) and, for some
  codes, the parity-check matrix as (row, column) pairs;
- `bp_decoder.npz`: `LDPCBPDecoder` on a random (100, 50) LDPC code: every
  check-node rule, hard and soft outputs, callbacks, a layered schedule, the
  internal state, and gradients of the soft output;
- `decoder_5g.npz`: `LDPC5GDecoder` on noisy 5G codewords: information bits or
  whole codewords, the output interleaver, layered decoding, no pruning, HARQ
  with two redundancy versions, and the internal state.

Everything runs in double precision on CPU.

    python tools/fixtures/phy/fec/ldpc.py
"""

from pathlib import Path

import numpy as np
import sionna
import torch
from sionna.phy.fec.coding import load_parity_check_examples
from sionna.phy.fec.ldpc import LDPC5GDecoder, LDPC5GEncoder, LDPCBPDecoder

OUT = Path(__file__).parents[4] / "fixtures" / "phy" / "fec" / "ldpc"
VERSION = {"sionna_version": np.str_(sionna.__version__)}
D = torch.float64


def save(name, arrays):
    OUT.mkdir(parents=True, exist_ok=True)
    arrays = {k: np.asarray(v.detach() if isinstance(v, torch.Tensor) else v)
              for k, v in arrays.items()}
    np.savez_compressed(OUT / name, **VERSION, **arrays)
    print(f"wrote {OUT / name}: {len(arrays)} arrays")


def bits(shape, seed):
    return torch.randint(0, 2, shape, generator=torch.Generator().manual_seed(seed)).to(D)


# ---------------------------------------------------------------------------
# Encoder

ENCODER_CASES = [
    # name,         k,    n,     base graph, bits/symbol, redundancy versions
    ("k12_n40",     12,   40,    None, None, None),
    ("k100_n200",   100,  200,   None, None, None),
    ("k300_n500",   300,  500,   None, None, None),
    ("k600_n900",   600,  900,   None, None, None),
    ("k700_n1000",  700,  1000,  None, None, None),
    ("k1000_n1200", 1000, 1200,  None, None, None),   # base graph 1
    ("k4000_n6000", 4000, 6000,  None, None, None),   # base graph 1, k > 3824
    ("k8448_n9200", 8448, 9200,  None, None, None),   # the largest k
    ("k200_n400_bg1", 200, 400,  "bg1", None, None),  # a forced base graph
    ("k100_n200_qam16", 100, 200, None, 4, None),     # output interleaver
    ("k500_n1000_rv", 500, 1000, None, None, [0, 1, 2, 3]),
    ("k500_n1500_rv_qam64", 500, 1500, None, 6, [3, 0, 2]),
]
PCM_CASES = ("k100_n200", "k1000_n1200")

encoded = {}
for seed, (name, k, n, bg, nbps, rv) in enumerate(ENCODER_CASES):
    enc = LDPC5GEncoder(k, n, num_bits_per_symbol=nbps, bg=bg, precision="double", device="cpu")
    u = bits((3, k), seed)
    c = enc(u) if rv is None else enc(u, rv=rv)
    encoded |= {f"{name}/u": u.to(torch.uint8), f"{name}/c": c.to(torch.uint8),
                f"{name}/z": enc.z, f"{name}/k_ldpc": enc.k_ldpc, f"{name}/n_ldpc": enc.n_ldpc,
                f"{name}/bg": np.str_(enc._bg)}
    if name in PCM_CASES:
        rows, cols = enc.pcm.nonzero()
        encoded |= {f"{name}/pcm_rows": rows.astype(np.int32),
                    f"{name}/pcm_cols": cols.astype(np.int32)}
save("encoder.npz", encoded)

# ---------------------------------------------------------------------------
# The generic BP decoder, on a random (100, 50) LDPC code

pcm, k, n, _ = load_parity_check_examples(3)
g = torch.Generator().manual_seed(100)
llr = 2.5 * torch.randn(4, n, generator=g, dtype=D) + 1.0


def bp(name, llr_in=llr, msg=None, **kwargs):
    dec = LDPCBPDecoder(pcm, precision="double", device="cpu", **kwargs)
    out = dec(llr_in, msg_v2c=msg) if msg is not None else dec(llr_in)
    out = out if isinstance(out, tuple) else (out,)
    arrays = {f"{name}/x": out[0]}
    if len(out) == 2:
        arrays[f"{name}/state"] = out[1]
    return arrays, out


decoded = {"pcm": pcm.astype(np.uint8), "llr": llr}
for cn in ("boxplus-phi", "boxplus", "minsum", "offset-minsum", "identity"):
    decoded |= bp(f"{cn}/soft", cn_update=cn, hard_out=False, num_iter=6)[0]
decoded |= bp("phi/hard", hard_out=True, num_iter=6)[0]
decoded |= bp("phi/noclip", hard_out=False, num_iter=6, llr_max=None)[0]
decoded |= bp("phi/zero_iter", hard_out=False, num_iter=0)[0]
decoded |= bp("minsum/callbacks", cn_update="minsum", hard_out=False, num_iter=4,
              v2c_callbacks=[lambda m, it, x: 0.8 * m],
              c2v_callbacks=[lambda m, it: m * (1 + 0.1 * it)])[0]
schedule = np.stack([np.arange(0, 25), np.arange(25, 50)])
decoded |= bp("phi/schedule", hard_out=False, num_iter=3, cn_schedule=schedule)[0]

# The internal state, in Sionna's edge order, and decoding on from it.
state_arrays, (x, state) = bp("phi/state", hard_out=False, num_iter=3, return_state=True)
decoded |= state_arrays
decoded |= bp("phi/resume", msg=state, hard_out=False, num_iter=2, return_state=True)[0]
dec = LDPCBPDecoder(pcm, precision="double", device="cpu")
decoded |= {"edge_cn": dec._cn_idx.astype(np.int32), "edge_vn": dec._vn_idx.astype(np.int32)}

# Gradients of the soft output.
for cn in ("boxplus-phi", "minsum"):
    l = llr.clone().requires_grad_()
    x = LDPCBPDecoder(pcm, cn_update=cn, hard_out=False, num_iter=4, precision="double",
                      device="cpu")(l)
    (x * torch.linspace(-1, 1, x.numel(), dtype=D).reshape(x.shape)).sum().backward()
    decoded[f"{cn}/grad"] = l.grad
save("bp_decoder.npz", decoded)

# ---------------------------------------------------------------------------
# The 5G decoder, on noisy codewords

DECODER_CASES = [
    # name,              k,   n,   bits/symbol, decoder options
    ("k100_n200",        100, 200, None, {}),
    ("k100_n200_cw",     100, 200, None, {"return_infobits": False}),
    ("k100_n200_qam16",  100, 200, 4,    {"return_infobits": False}),
    ("k300_n500_layered", 300, 500, None, {"cn_schedule": "layered"}),
    ("k300_n500_noprune", 300, 500, None, {"prune_pcm": False}),
    ("k1000_n1200_minsum", 1000, 1200, None, {"cn_update": "minsum"}),
    ("k500_n1000_state", 500, 1000, None, {"return_state": True, "num_iter": 3}),
]

decoded_5g = {}
for seed, (name, k, n, nbps, options) in enumerate(DECODER_CASES):
    enc = LDPC5GEncoder(k, n, num_bits_per_symbol=nbps, precision="double", device="cpu")
    u = bits((3, k), 200 + seed)
    c = enc(u)
    g = torch.Generator().manual_seed(300 + seed)
    llr_ch = 4 * (2 * c - 1) + 3 * torch.randn(c.shape, generator=g, dtype=D)
    options = {"hard_out": False, "num_iter": 8} | options
    out = LDPC5GDecoder(enc, precision="double", device="cpu", **options)(llr_ch)
    out = out if isinstance(out, tuple) else (out,)
    decoded_5g |= {f"{name}/u": u.to(torch.uint8), f"{name}/llr": llr_ch, f"{name}/x": out[0]}
    if len(out) == 2:
        decoded_5g[f"{name}/state"] = out[1]

# HARQ: two redundancy versions of one codeword, combined.
enc = LDPC5GEncoder(200, 300, precision="double", device="cpu")
u = bits((2, 200), 400)
c = enc(u, rv=[0, 2])
llr_ch = 2 * (2 * c - 1) + 2 * torch.randn(c.shape, generator=torch.Generator().manual_seed(401),
                                            dtype=D)
x = LDPC5GDecoder(enc, hard_out=False, num_iter=8, harq_mode=True, precision="double",
                  device="cpu")(llr_ch, rv=[0, 2])
decoded_5g |= {"harq/u": u.to(torch.uint8), "harq/llr": llr_ch, "harq/x": x}
save("decoder_5g.npz", decoded_5g)
