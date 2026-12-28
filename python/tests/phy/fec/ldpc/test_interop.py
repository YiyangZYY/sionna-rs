"""Feed Sionna 2.2.1's phy/fec/ldpc/encoding.py output to the local decoder.

Committed codewords exercise the boundary without Sionna installed. The optional
live comparison also checks soft outputs against phy/fec/ldpc/decoding.py.
"""

import pytest
import torch
from conftest import load

from sionna_rs.phy.fec.ldpc import LDPC5GDecoder, LDPC5GEncoder


@pytest.mark.parametrize("name,nbps,bg,rv", [
    ("k100_n200_qam16", 4, None, None),
    ("k200_n400_bg1", None, "bg1", None),
    ("k700_n1000", None, None, None),
    ("k500_n1000_rv", None, None, [0, 1, 2, 3]),
    ("k500_n1500_rv_qam64", 6, None, [3, 0, 2]),
])
def test_decodes_official_codewords(name, nbps, bg, rv):
    fixture = load("phy/fec/ldpc/encoder.npz")
    bits = torch.from_numpy(fixture[f"{name}/u"]).float()
    coded = torch.from_numpy(fixture[f"{name}/c"]).float()
    code = LDPC5GEncoder(bits.shape[-1], coded.shape[-1], num_bits_per_symbol=nbps, bg=bg)
    logits = 10 * (2 * coded - 1)  # Positive values favour one.
    for hard_out in (True, False):
        decoder = LDPC5GDecoder(code, num_iter=5, hard_out=hard_out, harq_mode=rv is not None)
        out = decoder(logits, rv=rv)
        assert out.shape == bits.shape
        assert torch.equal(out if hard_out else (out > 0).float(), bits)


@pytest.mark.parametrize("k,n,nbps,batch,rv", [
    (512, 1024, 4, (2, 3), None),
    (700, 1000, 4, (1,), None),
    (200, 300, 6, (2, 3), [0, 2]),
    (500, 1500, 6, (3,), [3, 0, 2, 1]),
    *((500, 1000, None, (1,), [i]) for i in range(4)),
])
def test_live_sionna_encoder_and_decoder(k, n, nbps, batch, rv):
    ldpc = pytest.importorskip("sionna.phy.fec.ldpc")
    config = dict(k=k, n=n, num_bits_per_symbol=nbps, device="cpu")
    encoder = ldpc.LDPC5GEncoder(**config, precision="double")
    code = LDPC5GEncoder(**config)
    rng = torch.Generator().manual_seed(98)
    bits = torch.randint(2, (*batch, k), generator=rng, dtype=torch.float64)
    coded = encoder(bits, rv=rv)
    logits = 3 * (2 * coded - 1) + 0.6 * torch.randn(coded.shape, generator=rng, dtype=coded.dtype)

    # A lone nonzero RV can omit essential bits. Compare against the reference
    # decoder even when the original information bits cannot be recovered.
    options = dict(num_iter=5, harq_mode=rv is not None, device="cpu")
    for hard_out in (True, False):
        reference = ldpc.LDPC5GDecoder(encoder, hard_out=hard_out, precision="double", **options)
        decoder = LDPC5GDecoder(code, hard_out=hard_out, **options)
        expected = reference(logits, rv=rv)
        actual = decoder(logits, rv=rv)
        assert actual.shape == bits.shape
        if hard_out:
            assert torch.equal(actual, expected)
        else:
            torch.testing.assert_close(actual, expected, rtol=1e-8, atol=1e-8)


def test_redundancy_versions_require_harq():
    code = LDPC5GEncoder(100, 200)
    logits = torch.zeros(2, 200)
    decoder = LDPC5GDecoder(code, num_iter=1)
    assert torch.equal(decoder(logits), decoder(logits, rv=[0]))
    for rv in ([], [1], [0, 2]):
        with pytest.raises(ValueError, match="harq_mode"):
            decoder(logits, rv=rv)

    harq = LDPC5GDecoder(code, harq_mode=True, num_iter=1)
    for rv in ([], [4], [-1]):
        with pytest.raises(ValueError, match="rv"):
            harq(logits, rv=rv)
    for malformed in (logits[0], logits.unsqueeze(1)):
        with pytest.raises(ValueError, match=r"len\(rv\)"):
            harq(malformed, rv=[0, 2])
