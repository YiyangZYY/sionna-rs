"""Monte Carlo batches from the QAM and OFDM links must draw fresh samples."""

import pytest
import torch
from conftest import gpu

from sionna_rs.links import CodedOFDMLink, CodedQAMLink
from sionna_rs.phy.channel.tr38901 import TDL
from sionna_rs.phy.ofdm import ResourceGrid
from sionna_rs.phy.utils import sim_ber


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
@pytest.mark.parametrize("channel", ["awgn", "rayleigh", "tdl"])
def test_sim_ber_draws_fresh_reproducible_batches(channel, device):
    if channel == "tdl":
        rg = ResourceGrid(3, 16, 15e3, device=device)
        tdl = TDL("A", 300e-9, 3.5e9, device=device)
        link = CodedOFDMLink(rg, tdl, fec=None, device=device)
    else:
        link = CodedQAMLink(192, 192, fec=None, channel=channel, device=device)

    batches = []
    link.register_forward_hook(lambda module, args, output: batches.append(output))
    for _ in range(2):
        torch.manual_seed(11)
        sim_ber(link, [0.0], batch_size=5, max_mc_iter=2, verbose=False)

    assert len(batches) == 4
    assert not torch.equal(batches[0][0], batches[1][0])
    for original, repeated in zip(batches[:2], batches[2:]):
        assert all(torch.equal(x, y) for x, y in zip(original, repeated))


def test_explicit_seed_preserves_source_and_does_not_advance_global_rng():
    link = CodedQAMLink(192, 192, fec=None, channel="rayleigh")
    state = torch.get_rng_state()
    u, u_hat = link(5, 0.0, seed=0, offset=3)
    bits, decoded = link(5, 0.0, seed=0, offset=3)
    expected = torch.randint(0, 2, (5, 192), generator=torch.Generator().manual_seed(3),
                             dtype=torch.float32)
    assert torch.equal(u, expected)
    assert torch.equal(u, bits)
    assert torch.equal(u_hat, decoded)
    assert torch.equal(state, torch.get_rng_state())
