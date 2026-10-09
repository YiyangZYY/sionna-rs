"""Test vectors for `phy/fec/polar`, from Sionna 2.2.1's
`sionna/phy/fec/polar/{utils,encoding,decoding}.py`.

Writes these files to `fixtures/phy/fec/polar/`:
- `utils.npz`: `generate_5g_ranking`, `generate_polar_transform_mat`,
  `generate_rm_code`, `generate_dense_polar`;
- `encoder.npz`: `PolarEncoder` and `Polar5GEncoder` (uplink CRC6/CRC11,
  downlink CRC24C, puncturing, shortening, repetition);
- `decoders.npz`: `PolarSCDecoder`, `PolarSCLDecoder` (with/without CRC,
  list sizes 1/4/8, input de-interleaver, `return_crc_status`),
  `PolarBPDecoder` (hard/soft output and gradients), and `Polar5GDecoder`
  (SC, SCL, BP, uplink/downlink, puncturing/shortening/repetition,
  `return_crc_status`).

Everything runs in double precision on CPU.

    python tools/fixtures/phy/fec/polar.py
"""

from pathlib import Path

import numpy as np
import sionna
import torch
from sionna.phy.fec.polar import (
    Polar5GDecoder,
    Polar5GEncoder,
    PolarBPDecoder,
    PolarEncoder,
    PolarSCDecoder,
    PolarSCLDecoder,
    generate_5g_ranking,
    generate_dense_polar,
    generate_polar_transform_mat,
    generate_rm_code,
)

OUT = Path(__file__).parents[4] / "fixtures" / "phy" / "fec" / "polar"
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


def noisy_llr(cw, sigma, seed):
    g = torch.Generator().manual_seed(seed)
    # Logit ln(Pr(1)/Pr(0)): positive for bit 1, negative for bit 0.
    return (2.0 * cw - 1.0) * 2.0 + sigma * torch.randn(cw.shape, generator=g, dtype=D)


# ---------------------------------------------------------------------------
# Utils

utils_arr = {}
for k, n in [(16, 32), (100, 256), (512, 1024)]:
    f_sorted, i_sorted = generate_5g_ranking(k, n, sort=True)
    f_unsorted, i_unsorted = generate_5g_ranking(k, n, sort=False)
    utils_arr |= {
        f"rank_{k}_{n}/frozen": f_sorted,
        f"rank_{k}_{n}/info": i_sorted,
        f"rank_{k}_{n}/frozen_unsorted": f_unsorted,
        f"rank_{k}_{n}/info_unsorted": i_unsorted,
    }
for lift in (1, 3, 5):
    utils_arr[f"transform_{lift}"] = generate_polar_transform_mat(lift).astype(np.uint8)
for r, m in [(1, 4), (2, 5)]:
    f, i, n, k, d_min = generate_rm_code(r, m)
    utils_arr |= {
        f"rm_{r}_{m}/frozen": f,
        f"rm_{r}_{m}/info": i,
        f"rm_{r}_{m}/n": n,
        f"rm_{r}_{m}/k": k,
        f"rm_{r}_{m}/d_min": d_min,
    }
f64, _ = generate_5g_ranking(32, 64)
pcm, gm = generate_dense_polar(f64, 64, verbose=False)
utils_arr |= {"dense_32_64/pcm": pcm.astype(np.uint8), "dense_32_64/gm": gm.astype(np.uint8)}
save("utils.npz", utils_arr)

# ---------------------------------------------------------------------------
# Encoders

enc_arr = {}
for seed, (k, n) in enumerate([(16, 32), (64, 128), (100, 256)]):
    frozen, _ = generate_5g_ranking(k, n)
    enc = PolarEncoder(frozen, n, precision="double", device="cpu")
    u = bits((4, k), seed)
    c = enc(u)
    enc_arr |= {
        f"polar_{k}_{n}/frozen": frozen,
        f"polar_{k}_{n}/u": u.to(torch.uint8),
        f"polar_{k}_{n}/c": c.to(torch.uint8),
    }

ENC_5G_CASES = [
    # name,            k,   n,   channel_type
    ("ul_crc6_short",  15,  48,  "uplink"),    # 12<=k<=19 (CRC6), shortening
    ("ul_punct",       40,  160, "uplink"),    # CRC11, puncturing (K/E <= 7/16)
    ("ul_short",       100, 180, "uplink"),    # CRC11, shortening (K/E > 7/16)
    ("ul_rep",         64,  600, "uplink"),    # CRC11, repetition (E >= N)
    ("dl_punct",       32,  180, "downlink"),  # CRC24C, input interleaver, puncturing
    ("dl_short",       80,  160, "downlink"),  # CRC24C, input interleaver, shortening
    ("dl_rep",         40,  320, "downlink"),  # CRC24C, input interleaver, repetition
]
for seed, (name, k, n, ch) in enumerate(ENC_5G_CASES, start=10):
    enc = Polar5GEncoder(k, n, channel_type=ch, precision="double", device="cpu")
    u = bits((4, k), seed)
    c = enc(u)
    enc_arr |= {
        f"5g_{name}/u": u.to(torch.uint8),
        f"5g_{name}/c": c.to(torch.uint8),
        f"5g_{name}/n_polar": enc.n_polar,
        f"5g_{name}/k_polar": enc.k_polar,
        f"5g_{name}/frozen": enc.frozen_pos,
    }
save("encoder.npz", enc_arr)

# ---------------------------------------------------------------------------
# Decoders: SC, SCL, BP, and 5G

dec_arr = {}
frozen, _ = generate_5g_ranking(32, 64)
enc = PolarEncoder(frozen, 64, precision="double", device="cpu")
u = bits((4, 32), 50)
cw = enc(u)
llr = noisy_llr(cw, 2.2, 51)
dec_arr |= {"base/frozen": frozen, "base/u": u.to(torch.uint8), "base/llr": llr}

# SC
sc = PolarSCDecoder(frozen, 64, precision="double", device="cpu")
dec_arr["sc/u_hat"] = sc(llr).to(torch.uint8)

# SCL without CRC (L=1, L=4, L=8)
for list_size in (1, 4, 8):
    scl = PolarSCLDecoder(frozen, 64, list_size=list_size, precision="double", device="cpu")
    dec_arr[f"scl_L{list_size}/u_hat"] = scl(llr).to(torch.uint8)

# SCL with CRC11 and return_crc_status
from sionna.phy.fec.crc import CRCEncoder as SionnaCRCEncoder

crc_enc = SionnaCRCEncoder("CRC11", k=21, precision="double", device="cpu")
u_crc_info = bits((4, 21), 52)
u_crc = crc_enc(u_crc_info)
cw_crc = enc(u_crc)
llr_crc = noisy_llr(cw_crc, 2.5, 53)
scl_crc = PolarSCLDecoder(
    frozen, 64, list_size=8, crc_degree="CRC11", return_crc_status=True,
    precision="double", device="cpu",
)
u_hat_crc, crc_ok = scl_crc(llr_crc)
dec_arr |= {
    "scl_crc/llr": llr_crc,
    "scl_crc/u_hat": u_hat_crc.to(torch.uint8),
    "scl_crc/crc_ok": crc_ok,
}

# BP (hard and soft + gradients)
bp_hard = PolarBPDecoder(frozen, 64, num_iter=10, hard_out=True, precision="double", device="cpu")
bp_soft = PolarBPDecoder(frozen, 64, num_iter=10, hard_out=False, precision="double", device="cpu")
dec_arr["bp/hard"] = bp_hard(llr).to(torch.uint8)
llr_grad = llr.clone().requires_grad_(True)
soft_out = bp_soft(llr_grad)
soft_out.pow(2).sum().backward()
dec_arr |= {"bp/soft": soft_out, "bp/grad": llr_grad.grad}

# Polar5GDecoder: SC, SCL, BP across uplink/downlink & rate-matching modes
DEC_5G_CASES = [
    ("ul_punct_scl", 40, 160, "uplink", "SCL", 8, True),
    ("ul_short_sc", 100, 180, "uplink", "SC", 8, True),
    ("ul_rep_bp", 64, 600, "uplink", "BP", 8, True),
    ("dl_punct_scl", 32, 180, "downlink", "SCL", 8, True),
    ("dl_short_scl", 80, 160, "downlink", "SCL", 4, False),
    ("dl_rep_sc", 40, 320, "downlink", "SC", 8, False),
]
for seed, (name, k, n, ch, dtype_dec, ls, ret_crc) in enumerate(DEC_5G_CASES, start=60):
    e5g = Polar5GEncoder(k, n, channel_type=ch, precision="double", device="cpu")
    d5g = Polar5GDecoder(
        e5g, dec_type=dtype_dec, list_size=ls, num_iter=10,
        return_crc_status=ret_crc, precision="double", device="cpu",
    )
    u5g = bits((4, k), seed)
    llr5g = noisy_llr(e5g(u5g), 2.0, seed + 100)
    out = d5g(llr5g)
    if ret_crc:
        u_hat, status = out
        dec_arr[f"5g_{name}/crc_ok"] = status
    else:
        u_hat = out
    dec_arr |= {
        f"5g_{name}/llr": llr5g,
        f"5g_{name}/u_hat": u_hat.to(torch.uint8),
    }

save("decoders.npz", dec_arr)
