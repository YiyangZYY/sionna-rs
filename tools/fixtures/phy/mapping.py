"""Test vectors for `phy/mapping`, from Sionna 2.2.1's `sionna/phy/mapping.py`.

Writes three files to `fixtures/phy/mapping/`:
- `constellation.npz`: `qam` and `pam` points for every size the tests use;
- `mapper.npz`: bits and the symbols `Mapper` maps them to;
- `demapper.npz`: `Demapper` inputs, LLRs, and the gradients of `llr.sum()`
  with respect to `y` and `no`, in single and double precision.

    python tools/fixtures/phy/mapping.py
"""

from pathlib import Path

import numpy as np
import sionna
import torch
from sionna.phy.mapping import Constellation, Demapper, Mapper, pam, qam

OUT = Path(__file__).parents[3] / "fixtures" / "phy" / "mapping"
VERSION = {"sionna_version": np.str_(sionna.__version__)}


def save(name, arrays):
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / name, **VERSION, **arrays)
    print(f"wrote {OUT / name}: {len(arrays)} arrays")


# ---------------------------------------------------------------------------
# Constellations

points = {}
for k in (2, 4, 6, 8, 10):
    points[f"qam/{k}"] = qam(k, precision="double")
for k in (1, 2, 3, 4):
    points[f"pam/{k}"] = pam(k, precision="double")
save("constellation.npz", points)

# ---------------------------------------------------------------------------
# Mapper

g = torch.Generator().manual_seed(0)
mapped = {}
for kind, k in (("qam", 4), ("qam", 6), ("pam", 3)):
    bits = torch.randint(0, 2, (3, 8 * k), generator=g, dtype=torch.int32)
    x, ind = Mapper(kind, k, return_indices=True, precision="double", device="cpu")(bits)
    mapped |= {f"{kind}{k}/bits": bits.numpy(), f"{kind}{k}/x": x.numpy(),
               f"{kind}{k}/ind": ind.numpy()}
save("mapper.npz", mapped)

# ---------------------------------------------------------------------------
# Demapper

CASES = [
    # name,              constellation, bits/symbol, shape of y, noise variance, method
    ("qpsk_app",         "qam", 2, (4, 16),  0.1,   "app"),
    ("qpsk_maxlog",      "qam", 2, (4, 16),  0.1,   "maxlog"),
    ("qam16_app",        "qam", 4, (2, 100), 0.05,  "app"),
    ("qam16_maxlog",     "qam", 4, (2, 100), 0.05,  "maxlog"),
    ("qam64_app",        "qam", 6, (3, 50),  0.2,   "app"),
    ("qam64_maxlog",     "qam", 6, (3, 50),  0.2,   "maxlog"),
    ("qam256_app",       "qam", 8, (2, 64),  0.01,  "app"),
    ("pam8_app",         "pam", 3, (2, 40),  0.1,   "app"),
    # large negative exponents: is the log-sum-exp numerically stable?
    ("qam16_app_lowno",  "qam", 4, (2, 100), 1e-4,  "app"),
    # one noise variance per symbol, and one per row broadcast over the symbols
    ("qam16_app_vecno",  "qam", 4, (2, 100), "symbol", "app"),
    ("qam16_maxlog_rowno", "qam", 4, (2, 100), "row", "maxlog"),
]


def demapper_case(kind, k, shape, no_value, method, precision, seed):
    g = torch.Generator().manual_seed(seed)
    rdtype = torch.float64 if precision == "double" else torch.float32
    cdtype = torch.complex128 if precision == "double" else torch.complex64

    c = Constellation(kind, k, precision=precision, device="cpu")
    pts = c()
    x = pts[torch.randint(len(pts), shape, generator=g)]
    noise = torch.view_as_complex(torch.randn(*shape, 2, generator=g, dtype=rdtype)) / 8
    y = (x + noise).to(cdtype).requires_grad_()
    if no_value == "symbol":
        no = 0.01 + 0.3 * torch.rand(shape, generator=g, dtype=rdtype)
    elif no_value == "row":
        no = 0.01 + 0.3 * torch.rand(shape[0], 1, generator=g, dtype=rdtype)
    else:
        no = torch.tensor(no_value, dtype=rdtype)
    no.requires_grad_()

    llr = Demapper(method, constellation=c, precision=precision, device="cpu")(y, no)
    llr.sum().backward()
    return {"y": y.detach().numpy(), "no": no.detach().numpy(), "points": pts.numpy(),
            "llr": llr.detach().numpy(), "grad_y": y.grad.numpy(), "grad_no": no.grad.numpy(),
            "maxlog": np.bool_(method == "maxlog")}


demapped = {}
for seed, (name, kind, k, shape, no_value, method) in enumerate(CASES):
    for precision in ("single", "double"):
        for key, v in demapper_case(kind, k, shape, no_value, method, precision, seed).items():
            demapped[f"{name}/{precision}/{key}"] = v
save("demapper.npz", demapped)
