"""Test vectors for `phy/fec/turbo`.

Writes `fixtures/phy/fec/turbo.npz` in double precision on CPU: for several
codes (constraint length, rate 1/3 or 1/2, terminated or not, all with the
3GPP interleaver), the `TurboEncoder` codewords of random bits, and the
`TurboDecoder` outputs (map, log, maxlog soft; map hard) on noisy logits.

    python tools/fixtures/phy/fec/turbo.py
"""

from pathlib import Path

import numpy as np
import sionna
import torch
from sionna.phy.fec.turbo import TurboDecoder, TurboEncoder

OUT = Path(__file__).parents[4] / "fixtures" / "phy" / "fec"
VERSION = {"sionna_version": np.str_(sionna.__version__)}
D = dict(precision="double", device="cpu")
# (name, encoder arguments, k): k = 50 is not a QPP size, so the interleaver
# prunes the next one.
CODES = (
    ("k4_r3_term", dict(constraint_length=4, rate=1 / 3, terminate=True), 40),
    ("k3_r2", dict(constraint_length=3, rate=1 / 2), 48),
    ("k4_r2_term", dict(constraint_length=4, rate=1 / 2, terminate=True), 50),
    ("k5_r3", dict(constraint_length=5, rate=1 / 3), 64),
)
NUM_ITER = 3


def main():
    sionna.phy.config.device = "cpu"
    g = torch.Generator().manual_seed(3)
    arrays = {}
    for name, kwargs, k in CODES:
        encoder = TurboEncoder(**kwargs, **D)
        bits = torch.randint(0, 2, (5, k), generator=g).to(torch.float64)
        cw = encoder(bits)
        llr = (2 * cw - 1) * 1.5 + torch.randn(cw.shape, generator=g, dtype=torch.float64) * 1.5
        llr = llr.to(torch.float32).to(torch.float64)  # exact in float32
        arrays[f"{name}_bits"], arrays[f"{name}_cw"] = bits.numpy(), cw.numpy()
        arrays[f"{name}_llr"] = llr.numpy().astype(np.float32)
        for algorithm in ("map", "log", "maxlog"):
            dec = TurboDecoder(encoder, num_iter=NUM_ITER, hard_out=False, algorithm=algorithm, **D)
            arrays[f"{name}_{algorithm}"] = dec(llr).numpy()
        arrays[f"{name}_hard"] = TurboDecoder(encoder, num_iter=NUM_ITER, **D)(llr).numpy()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "turbo.npz"
    np.savez_compressed(path, **VERSION, **arrays)
    print(f"wrote {path}: {len(arrays)} arrays, {path.stat().st_size} bytes")


if __name__ == "__main__":
    main()
