"""Test vectors for `phy/fec/coding`, `phy/fec/linear` (encoder) and `phy/fec/conv`.

Writes `fixtures/phy/fec/conv_linear.npz` in double precision on CPU:
- the systematic forms and G <-> H conversions of the example codes, and an
  alist parsed into a matrix;
- `LinearEncoder` from a generator and from a parity-check matrix;
- the trellis tables of feed-forward and recursive codes;
- `ConvEncoder` for several codes, terminated or not, and the Viterbi
  (soft and hard) and BCJR (map, log, maxlog; soft and hard, with a priori
  LLRs) decoders on noisy LLRs of those codewords.

    python tools/fixtures/phy/fec/conv_linear.py
"""

from pathlib import Path

import numpy as np
import sionna
import torch
from sionna.phy.fec.coding import (
    alist2mat,
    gm2pcm,
    load_parity_check_examples,
    make_systematic,
    pcm2gm,
)
from sionna.phy.fec.conv import BCJRDecoder, ConvEncoder, ViterbiDecoder
from sionna.phy.fec.conv.utils import Trellis, resolve_gen_poly
from sionna.phy.fec.linear import LinearEncoder

OUT = Path(__file__).parents[4] / "fixtures" / "phy" / "fec"
VERSION = {"sionna_version": np.str_(sionna.__version__)}
D = dict(precision="double", device="cpu")
TABLES = ("to_nodes", "from_nodes", "op_mat", "ip_by_tonode", "op_by_tonode", "op_by_fromnode")
# (name, encoder arguments): feed-forward and recursive, rate 1/2 and 1/3.
CODES = (
    ("ff_r2_k3", dict(rate=1 / 2, constraint_length=3)),
    ("ff_r3_k5_term", dict(rate=1 / 3, constraint_length=5, terminate=True)),
    ("rsc_k4_term", dict(gen_poly=("1011", "1101"), rsc=True, terminate=True)),
    ("rsc_k3", dict(gen_poly=("111", "101"), rsc=True)),
)


def coding(arrays):
    for pcm_id in (0, 1, 3):
        pcm, k, n, _ = load_parity_check_examples(pcm_id)
        arrays[f"pcm_{pcm_id}"] = pcm
        sys_pcm, _ = make_systematic(pcm, is_pcm=True)
        arrays[f"pcm_{pcm_id}_systematic"] = sys_pcm
        gm = pcm2gm(pcm)
        arrays[f"pcm_{pcm_id}_gm"] = gm
        arrays[f"pcm_{pcm_id}_gm_pcm"] = gm2pcm(gm)
    arrays["alist_pcm"] = alist2mat(_hamming_alist(), verbose=False)[0]

    g = torch.Generator().manual_seed(0)
    pcm = arrays["pcm_1"]
    gm = arrays["pcm_1_gm"]
    bits = torch.randint(0, 2, (5, gm.shape[0]), generator=g).to(torch.float64)
    arrays["linear_bits"] = bits.numpy()
    arrays["linear_cw_gm"] = LinearEncoder(gm, **D)(bits).numpy()
    arrays["linear_cw_pcm"] = LinearEncoder(pcm, is_pcm=True, **D)(bits).numpy()


def _hamming_alist():
    # H of the (7,4) Hamming code: rows 1110100, 0111010, 1101001 (1-based).
    h = np.array([[1, 1, 1, 0, 1, 0, 0], [0, 1, 1, 1, 0, 1, 0], [1, 1, 0, 1, 0, 0, 1]])
    m, n = h.shape
    vn = [[int(r) + 1 for r in np.nonzero(h[:, v])[0]] for v in range(n)]
    cn = [[int(v) + 1 for v in np.nonzero(h[c])[0]] for c in range(m)]
    return ([[n, m], [max(map(len, vn)), max(map(len, cn))], [len(x) for x in vn],
             [len(x) for x in cn]] + vn + cn)


def conv(arrays):
    g = torch.Generator().manual_seed(1)
    k = 24
    for name, kwargs in CODES:
        trellis = Trellis(**_poly(kwargs), device="cpu")
        for table in TABLES:
            arrays[f"{name}_trellis_{table}"] = getattr(trellis, table).numpy()

        encoder = ConvEncoder(**kwargs, **D)
        bits = torch.randint(0, 2, (6, k), generator=g).to(torch.float64)
        cw = encoder(bits)
        arrays[f"{name}_bits"], arrays[f"{name}_cw"] = bits.numpy(), cw.numpy()
        # Noisy LLRs (positive means 1), at a moderate SNR so some bits are wrong.
        llr = (2 * cw - 1) * 2.0 + torch.randn(cw.shape, generator=g, dtype=torch.float64) * 2.0
        arrays[f"{name}_llr"] = llr.numpy()
        hard = (llr > 0).to(torch.float64)
        arrays[f"{name}_viterbi_soft"] = ViterbiDecoder(encoder=encoder, **D)(llr).numpy()
        arrays[f"{name}_viterbi_hard"] = ViterbiDecoder(encoder=encoder, method="hard", **D)(
            hard).numpy()
        # Not `return_info_bits=False`: Sionna 2.2.1 returns one integer per
        # symbol there and then fails to reshape it into n bits.
        num_syms = cw.shape[-1] // len(encoder.gen_poly)
        llr_a = torch.randn(6, num_syms, generator=g, dtype=torch.float64)
        arrays[f"{name}_llr_a"] = llr_a.numpy()
        for algorithm in ("map", "log", "maxlog"):
            soft = BCJRDecoder(encoder=encoder, hard_out=False, algorithm=algorithm, **D)
            arrays[f"{name}_bcjr_{algorithm}"] = soft(llr).numpy()
            arrays[f"{name}_bcjr_{algorithm}_apriori"] = soft(llr, llr_a=llr_a).numpy()
        arrays[f"{name}_bcjr_hard"] = BCJRDecoder(encoder=encoder, **D)(llr).numpy()


def _poly(kwargs):
    gen_poly = resolve_gen_poly(kwargs.get("gen_poly"), kwargs.get("rate"),
                                kwargs.get("constraint_length"))
    return {"gen_poly": gen_poly, "rsc": kwargs.get("rsc", False)}


def main():
    sionna.phy.config.device = "cpu"
    arrays = {}
    coding(arrays)
    conv(arrays)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "conv_linear.npz"
    np.savez_compressed(path, **VERSION, **arrays)
    print(f"wrote {path}: {len(arrays)} arrays, {path.stat().st_size} bytes")


if __name__ == "__main__":
    main()
