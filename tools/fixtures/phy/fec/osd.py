"""Test vectors for `phy/fec/linear` (decoder).

Writes `fixtures/phy/fec/osd.npz` in double precision on CPU: `OSDecoder`
outputs of several orders on noisy logits of random codewords of the
example codes (Hamming (7,4), BCH (63,45), LDPC (100,50)), the matrix given
as G or as H.

    python tools/fixtures/phy/fec/osd.py
"""

from pathlib import Path

import numpy as np
import sionna
import torch
from sionna.phy.fec.coding import load_parity_check_examples, pcm2gm
from sionna.phy.fec.linear import LinearEncoder, OSDecoder

OUT = Path(__file__).parents[4] / "fixtures" / "phy" / "fec"
VERSION = {"sionna_version": np.str_(sionna.__version__)}
D = dict(precision="double", device="cpu")
# (pcm id, orders, decoder built from H rather than G)
CASES = ((0, (0, 1, 4), False), (1, (0, 1, 2), True), (3, (1, 2), False))


def main():
    sionna.phy.config.device = "cpu"
    g = torch.Generator().manual_seed(5)
    arrays = {}
    for pcm_id, orders, from_pcm in CASES:
        pcm, k, n, _ = load_parity_check_examples(pcm_id)
        gm = pcm2gm(pcm)
        bits = torch.randint(0, 2, (8, k), generator=g).to(torch.float64)
        cw = LinearEncoder(gm, **D)(bits)
        llr = (2 * cw - 1) * 2.0 + torch.randn(cw.shape, generator=g, dtype=torch.float64) * 2.0
        llr = llr.to(torch.float32).to(torch.float64)  # exact in float32
        arrays[f"code{pcm_id}_gm"] = gm.astype(np.uint8)
        arrays[f"code{pcm_id}_cw"] = cw.numpy().astype(np.uint8)
        arrays[f"code{pcm_id}_llr"] = llr.numpy().astype(np.float32)
        for t in orders:
            dec = OSDecoder(pcm if from_pcm else gm, t=t, is_pcm=from_pcm, **D)
            arrays[f"code{pcm_id}_t{t}"] = dec(llr).numpy().astype(np.uint8)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "osd.npz"
    np.savez_compressed(path, **VERSION, **arrays)
    print(f"wrote {path}: {len(arrays)} arrays, {path.stat().st_size} bytes")


if __name__ == "__main__":
    main()
