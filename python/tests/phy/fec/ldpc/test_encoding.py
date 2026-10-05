"""`LDPC5GEncoder` against Sionna 2.2.1."""

import pytest
import torch
from conftest import load

from sionna_rs.phy.fec.ldpc import LDPC5GEncoder

SIONNA = load("phy/fec/ldpc/encoder.npz")

CASES = [
    # name,         k,    n,     base graph, bits/symbol, redundancy versions
    ("k12_n40",     12,   40,    None, None, None),
    ("k100_n200",   100,  200,   None, None, None),
    ("k300_n500",   300,  500,   None, None, None),
    ("k600_n900",   600,  900,   None, None, None),
    ("k700_n1000",  700,  1000,  None, None, None),
    ("k1000_n1200", 1000, 1200,  None, None, None),
    ("k4000_n6000", 4000, 6000,  None, None, None),
    ("k8448_n9200", 8448, 9200,  None, None, None),
    ("k200_n400_bg1", 200, 400,  "bg1", None, None),
    ("k100_n200_qam16", 100, 200, None, 4, None),
    ("k500_n1000_rv", 500, 1000, None, None, [0, 1, 2, 3]),
    ("k500_n1500_rv_qam64", 500, 1500, None, 6, [3, 0, 2]),
]


@pytest.mark.parametrize("name,k,n,bg,nbps,rv", CASES, ids=[c[0] for c in CASES])
def test_matches_sionna(name, k, n, bg, nbps, rv):
    enc = LDPC5GEncoder(k, n, num_bits_per_symbol=nbps, bg=bg)
    assert (enc.z, enc.k_ldpc, enc.n_ldpc, enc.bg) == (
        int(SIONNA[f"{name}/z"]), int(SIONNA[f"{name}/k_ldpc"]),
        int(SIONNA[f"{name}/n_ldpc"]), str(SIONNA[f"{name}/bg"]))
    u = torch.from_numpy(SIONNA[f"{name}/u"]).float()
    c = enc(u) if rv is None else enc(u, rv=rv)
    assert c.dtype == u.dtype
    assert torch.equal(c.to(torch.uint8), torch.from_numpy(SIONNA[f"{name}/c"]))


@pytest.mark.parametrize("name", ["k100_n200", "k1000_n1200"])
def test_parity_check_matrix_matches_sionna(name):
    k, n = (int(x[1:]) for x in name.split("_"))
    pcm = LDPC5GEncoder(k, n).pcm
    ours = set(map(tuple, pcm.indices().T.tolist()))
    sionna = set(zip(SIONNA[f"{name}/pcm_rows"].tolist(), SIONNA[f"{name}/pcm_cols"].tolist()))
    assert ours == sionna


@pytest.mark.parametrize("k,n", [(40, 100), (500, 700), (3000, 9000), (8000, 9000)])
def test_every_codeword_passes_every_check(k, n):
    enc = LDPC5GEncoder(k, n)
    s = torch.randint(0, 2, (4, enc.k_ldpc), dtype=torch.int32)
    s[:, k:] = 0  # fillers
    c = enc.encode(s)
    syndrome = torch.zeros(4, enc.n_ldpc - enc.k_ldpc, dtype=torch.int64)
    syndrome.index_add_(1, enc.pcm_rows, c[:, enc.pcm_cols].long())
    assert (syndrome % 2 == 0).all()


def test_shapes_and_dtypes():
    enc = LDPC5GEncoder(100, 200)
    assert enc(torch.zeros(2, 3, 100, dtype=torch.float64)).shape == (2, 3, 200)
    assert enc(torch.zeros(100, dtype=torch.int32)).dtype == torch.int32
    assert enc(torch.zeros(5, 100), rv=[0, 3]).shape == (5, 2, 200)


def test_invalid_parameters_are_refused():
    with pytest.raises(ValueError):
        LDPC5GEncoder(11, 100)       # k too small
    with pytest.raises(ValueError):
        LDPC5GEncoder(100, 101)      # coderate above 0.95
    with pytest.raises(ValueError):
        LDPC5GEncoder(100, 1000)     # coderate below 1/5
    with pytest.raises(ValueError):
        LDPC5GEncoder(100, 400, bg="bg1")  # base graph 1 below rate 1/3
    with pytest.raises(ValueError):
        LDPC5GEncoder(100, 200)(torch.zeros(5, 100), rv=[4])
    with pytest.raises(ValueError):
        LDPC5GEncoder(100, 200, check_input=True)(torch.full((100,), 2.0))
