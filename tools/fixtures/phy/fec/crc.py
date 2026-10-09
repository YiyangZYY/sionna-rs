"""Test vectors for `phy/fec/crc`, from Sionna 2.2.1's `sionna/phy/fec/crc.py`.

Writes `fixtures/phy/fec/crc/crc.npz`: information bits, CRC-encoded codewords,
and decoder outputs (clean and single-bit-corrupted) for all six 5G NR CRC
polynomials.

    python tools/fixtures/phy/fec/crc.py
"""

from pathlib import Path

import numpy as np
import sionna
import torch
from sionna.phy.fec.crc import CRCDecoder, CRCEncoder

OUT = Path(__file__).parents[4] / "fixtures" / "phy" / "fec" / "crc"
VERSION = {"sionna_version": np.str_(sionna.__version__)}

CASES = [
    ("CRC6", 12),
    ("CRC11", 20),
    ("CRC16", 64),
    ("CRC24A", 100),
    ("CRC24B", 48),
    ("CRC24C", 140),
]

arrays = {}
for seed, (poly, k) in enumerate(CASES):
    enc = CRCEncoder(poly, k=k, precision="double", device="cpu")
    dec = CRCDecoder(enc, precision="double", device="cpu")
    g = torch.Generator().manual_seed(seed)
    u = torch.randint(0, 2, (4, k), generator=g, dtype=torch.float64)
    c = enc(u)
    u_hat, valid = dec(c)
    bad = c.clone()
    bad[1, 0] = 1.0 - bad[1, 0]
    bad[3, -1] = 1.0 - bad[3, -1]
    _, bad_valid = dec(bad)
    arrays |= {
        f"{poly}/u": u.to(torch.uint8).numpy(),
        f"{poly}/c": c.to(torch.uint8).numpy(),
        f"{poly}/u_hat": u_hat.to(torch.uint8).numpy(),
        f"{poly}/valid": valid.numpy(),
        f"{poly}/bad": bad.to(torch.uint8).numpy(),
        f"{poly}/bad_valid": bad_valid.numpy(),
    }

OUT.mkdir(parents=True, exist_ok=True)
np.savez_compressed(OUT / "crc.npz", **VERSION, **arrays)
print(f"wrote {OUT / 'crc.npz'}: {len(arrays)} arrays")
