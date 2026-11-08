"""Test vectors for the LDPC decoder callbacks (`phy/fec/ldpc/utils`).

Writes `fixtures/phy/fec/ldpc_utils.npz` in double precision on CPU, with
`LDPCBPDecoder` on the (100, 50) example LDPC code:
- `EXITCallback` (v2c) on noisy all-zero codewords: the mutual information
  per iteration;
- `DecoderStatisticsCallback` (c2v): the decoded counts per iteration and the
  derived rates;
- `WeightedBPCallback` with random weights, as a v2c and as a c2v callback:
  the soft outputs. The weights are stored in Sionna's edge order, with the
  edges' check and variable nodes, so a test can reorder them.

Sionna 2.2.1's callback orders each check node's weights by variable node,
but its decoder orders that node's messages otherwise, so in the c2v
direction each weight lands on another edge of the same check node. The
weight each edge actually receives there is stored as `c2v_applied`.

    python tools/fixtures/phy/fec/ldpc_utils.py
"""

from pathlib import Path

import numpy as np
import scipy.sparse as sp
import sionna
import torch
from sionna.phy.fec.coding import load_parity_check_examples
from sionna.phy.fec.ldpc import LDPCBPDecoder
from sionna.phy.fec.ldpc.utils import (DecoderStatisticsCallback, EXITCallback,
                                       WeightedBPCallback)

OUT = Path(__file__).parents[4] / "fixtures" / "phy" / "fec"
VERSION = {"sionna_version": np.str_(sionna.__version__)}
D = dict(precision="double", device="cpu")
NUM_ITER = 6


def main():
    sionna.phy.config.device = "cpu"
    g = torch.Generator().manual_seed(11)
    pcm, k, n, _ = load_parity_check_examples(3)
    arrays = {"pcm": pcm.astype(np.uint8)}

    # All-zero codewords: logits around -2 (bit 0), noise of std 2.
    llr = -2.0 + 2.0 * torch.randn(40, n, generator=g, dtype=torch.float64)
    llr = llr.to(torch.float32).to(torch.float64)
    arrays["llr"] = llr.numpy().astype(np.float32)

    exit_cb = EXITCallback(NUM_ITER)
    stats = DecoderStatisticsCallback(NUM_ITER)
    dec = LDPCBPDecoder(pcm, num_iter=NUM_ITER, v2c_callbacks=[exit_cb], c2v_callbacks=[stats],
                        hard_out=False, **D)
    dec(llr)
    dec(llr[:25])  # a second, smaller batch accumulates
    arrays["exit_mi"] = exit_cb.mi.numpy()
    arrays["stats_num_samples"] = stats.num_samples.numpy()
    arrays["stats_decoded"] = stats.num_decoded_cws.numpy()
    arrays["stats_success_rate"] = stats.success_rate.numpy()
    arrays["stats_avg_iter"] = stats.avg_number_iterations.numpy()

    cn, vn, _ = sp.find(sp.csr_matrix(pcm))
    num_edges = len(cn)
    weights = 0.5 + torch.rand(num_edges, generator=g, dtype=torch.float64)
    arrays["weights"], arrays["edge_cn"], arrays["edge_vn"] = weights.numpy(), cn, vn
    for direction in ("v2c", "c2v"):
        weighted = WeightedBPCallback(num_edges, pcm=pcm, **D)
        with torch.no_grad():
            weighted._edge_weights.copy_(weights)
        dec = LDPCBPDecoder(pcm, num_iter=NUM_ITER, hard_out=False, **D,
                            **{f"{direction}_callbacks": [weighted]})
        arrays[f"weighted_{direction}"] = dec(llr).detach().numpy()

    # The weight each edge (in Sionna's order) receives in the c2v direction:
    # slot j of check node c holds the decoder's edge there, and the weight of
    # the callback's edge there.
    csr = {(c, v): e for e, (c, v) in enumerate(zip(cn, vn))}
    dec_cn, dec_vn = dec._cn_idx_t.long().numpy(), dec._vn_idx_t.long().numpy()
    ids = torch.arange(1, len(dec_cn) + 1, dtype=torch.float64)[None]
    slots = dec._gather_to_cn(ids)[0][0].long().numpy() - 1
    cb_slots = weighted._cn_gather_idx.long().numpy()
    applied = np.zeros(num_edges)
    for c in range(pcm.shape[0]):
        for j in range(int(pcm[c].sum())):
            e = slots[c, j]
            applied[csr[(int(dec_cn[e]), int(dec_vn[e]))]] = weights[cb_slots[c, j]]
    arrays["c2v_applied"] = applied

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "ldpc_utils.npz"
    np.savez_compressed(path, **VERSION, **arrays)
    print(f"wrote {path}: {len(arrays)} arrays, {path.stat().st_size} bytes")


if __name__ == "__main__":
    main()
