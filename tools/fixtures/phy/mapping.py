"""Test vectors for `phy/mapping`, from Sionna 2.2.1's `sionna/phy/mapping.py`.

Writes these files to `fixtures/phy/mapping/`:
- `constellation.npz`: `qam` and `pam` points for every size the tests use;
- `mapper.npz`: bits and the symbols `Mapper` maps them to;
- `demapper.npz`: `Demapper` inputs, LLRs, and the gradients of `llr.sum()`
  with respect to `y` and `no`, in single and double precision;
- `demapper_prior.npz`: the same with priors on the bits (and their
  gradients), and with a trainable constellation (gradients to its points);
- `symbol_demapper.npz`: `SymbolDemapper` logits and hard decisions;
- `logits.npz`: `SymbolLogits2LLRs`, `LLRs2SymbolLogits` and
  `SymbolLogits2Moments`;
- `indices.npz`: `SymbolInds2Bits`, `QAM2PAM` and `PAM2QAM`.

The sources (`BinarySource`, `SymbolSource`, ...) are random and are tested
statistically instead.

    python tools/fixtures/phy/mapping.py
"""

from pathlib import Path

import numpy as np
import sionna
import torch
from sionna.phy.mapping import (PAM2QAM, QAM2PAM, Constellation, Demapper, LLRs2SymbolLogits,
                                Mapper, SymbolDemapper, SymbolInds2Bits, SymbolLogits2LLRs,
                                SymbolLogits2Moments, pam, qam)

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


# ---------------------------------------------------------------------------
# Demapper with priors, and with a trainable constellation (double precision)

D = torch.float64


def noisy(c, shape, g):
    pts = c()
    x = pts[torch.randint(len(pts), shape, generator=g)]
    return (x + torch.view_as_complex(torch.randn(*shape, 2, generator=g, dtype=D)) / 4).detach()


prior_cases = {}
for seed, (name, k, method, prior_shape) in enumerate([
    ("qam16_app_bits", 4, "app", "bits"),          # one prior [K] for every symbol
    ("qam16_maxlog_bits", 4, "maxlog", "bits"),
    ("qam16_app_full", 4, "app", "full"),          # one prior per symbol and bit
    ("qam64_maxlog_full", 6, "maxlog", "full"),
    ("pam8_app_full", 3, "app", "full"),
]):
    g = torch.Generator().manual_seed(100 + seed)
    kind = "pam" if name.startswith("pam") else "qam"
    c = Constellation(kind, k, precision="double", device="cpu")
    y = noisy(c, (3, 20), g).requires_grad_()
    no = torch.tensor(0.2, dtype=D, requires_grad=True)
    shape = (k,) if prior_shape == "bits" else (3, 20, k)
    prior = (3 * torch.randn(shape, generator=g, dtype=D)).requires_grad_()
    llr = Demapper(method, constellation=c, precision="double", device="cpu")(y, no, prior)
    llr.sum().backward()
    prior_cases |= {f"{name}/{key}": v for key, v in {
        "y": y.detach(), "no": no.detach(), "prior": prior.detach(), "points": c(),
        "llr": llr.detach(), "grad_y": y.grad, "grad_no": no.grad,
        "grad_prior": prior.grad, "maxlog": np.bool_(method == "maxlog")}.items()}

# A trainable custom constellation: gradients reach its points.
g = torch.Generator().manual_seed(200)
for method in ("app", "maxlog"):
    raw = torch.view_as_complex(torch.randn(16, 2, generator=g, dtype=D)).requires_grad_()
    c = Constellation("custom", 4, points=raw, normalize=True, center=True,
                      precision="double", device="cpu")
    y = noisy(c, (2, 30), g)
    # A float64 `no`: Sionna turns a Python float into a float32 tensor.
    no = torch.tensor(0.3, dtype=D)
    llr = Demapper(method, constellation=c, precision="double", device="cpu")(y, no)
    (llr * torch.linspace(-1, 1, llr.numel(), dtype=D).reshape(llr.shape)).sum().backward()
    prior_cases |= {f"trainable_{method}/{key}": v for key, v in {
        "raw": raw.detach(), "y": y, "llr": llr.detach(), "grad_raw": raw.grad}.items()}
save("demapper_prior.npz", {k: np.asarray(v) for k, v in prior_cases.items()})

# ---------------------------------------------------------------------------
# SymbolDemapper

symbols = {}
g = torch.Generator().manual_seed(300)
c = Constellation("qam", 4, precision="double", device="cpu")
y = noisy(c, (2, 25), g)
no = 0.05 + 0.3 * torch.rand(2, 25, generator=g, dtype=D)
prior = torch.randn(2, 25, 16, generator=g, dtype=D)
for name, p in (("noprior", None), ("prior", prior)):
    symbols[f"{name}/logits"] = SymbolDemapper(constellation=c, precision="double",
                                               device="cpu")(y, no, p)
    symbols[f"{name}/hard"] = SymbolDemapper(constellation=c, hard_out=True, precision="double",
                                             device="cpu")(y, no, p)
symbols |= {"y": y, "no": no, "prior": prior, "points": c()}
save("symbol_demapper.npz", {k: np.asarray(v) for k, v in symbols.items()})

# ---------------------------------------------------------------------------
# Logit and LLR conversions

logits = {}
g = torch.Generator().manual_seed(400)
z = 2 * torch.randn(3, 10, 16, generator=g, dtype=D)
prior = torch.randn(3, 10, 4, generator=g, dtype=D)
for method in ("app", "maxlog"):
    for name, p in (("noprior", None), ("prior", prior), ("bitprior", prior[0, 0])):
        f = SymbolLogits2LLRs(method, 4, precision="double", device="cpu")
        logits[f"{method}/{name}/llr"] = f(z, p)
    logits[f"{method}/hard"] = SymbolLogits2LLRs(method, 4, hard_out=True, precision="double",
                                                 device="cpu")(z, prior)
llr = 3 * torch.randn(3, 10, 4, generator=g, dtype=D)
logits["to_logits/llr"] = llr
logits["to_logits/logits"] = LLRs2SymbolLogits(4, precision="double", device="cpu")(llr)
logits["to_logits/hard"] = LLRs2SymbolLogits(4, hard_out=True, precision="double",
                                             device="cpu")(llr)
mean, var = SymbolLogits2Moments("qam", 4, precision="double", device="cpu")(z)
logits |= {"z": z, "prior": prior, "moments/mean": mean, "moments/var": var,
           "moments/points": Constellation("qam", 4, precision="double", device="cpu")()}
save("logits.npz", {k: np.asarray(v) for k, v in logits.items()})

# ---------------------------------------------------------------------------
# Symbol indices, bits, and QAM <-> PAM

indices = {}
for k in (2, 4, 6):
    ind = torch.arange(2**k).reshape(2, -1)
    indices[f"{k}/bits"] = SymbolInds2Bits(k, precision="double", device="cpu")(ind)
    p1, p2 = QAM2PAM(k, device="cpu")(ind)
    indices |= {f"{k}/pam1": p1, f"{k}/pam2": p2}
    m = 2 ** (k // 2)
    a, b = torch.meshgrid(torch.arange(m), torch.arange(m), indexing="ij")
    indices[f"{k}/qam"] = PAM2QAM(k, device="cpu")(a, b)
    g = torch.Generator().manual_seed(500 + k)
    l1, l2 = torch.randn(2, 5, m, generator=g, dtype=D)
    indices |= {f"{k}/logits1": l1, f"{k}/logits2": l2,
                f"{k}/qam_logits": PAM2QAM(k, hard_in_out=False, device="cpu")(l1, l2)}
save("indices.npz", {k: np.asarray(v) for k, v in indices.items()})
