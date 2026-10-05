"""The node updates of belief-propagation decoding.

Follows `vn_update_sum`, `cn_update_phi`, `cn_update_tanh`,
`cn_update_minsum`, `cn_update_offset_minsum` and the identity updates in
Sionna 2.2.1's `sionna/phy/fec/ldpc/decoding.py`, with the same signatures, so
that a decoder takes Sionna's updates or a user's own.

Messages are LLRs ln(Pr(0) / Pr(1)), as in the literature. Every update sees a
node's incoming messages as `msg`, `[batch, num_nodes, max_degree]`, with
`mask`, `[num_nodes, max_degree]`, 1 for a real edge and 0 for padding (whose
message is 0). Each outgoing message is extrinsic: it leaves out the message
that came in on its own edge.
"""

import torch
from torch import Tensor


def _clip(x: Tensor, llr_clipping: float | None) -> Tensor:
    return x if llr_clipping is None else x.clamp(-llr_clipping, llr_clipping)


def vn_update_sum(msg_c2v: Tensor, mask: Tensor, llr_ch: Tensor,
                  llr_clipping: float | None = None) -> tuple[Tensor, Tensor]:
    """Variable nodes: the channel LLR plus every incoming message.

    Returns the extrinsic messages to the check nodes, the total minus the
    message on the same edge, and the total itself (the bit's estimate,
    `[batch, num_nodes]`).
    """
    total = msg_c2v.sum(-1) + llr_ch
    extrinsic = (total.unsqueeze(-1) - msg_c2v) * mask
    return _clip(extrinsic, llr_clipping), _clip(total, llr_clipping)


def vn_update_identity(msg_c2v: Tensor, mask: Tensor, llr_ch: Tensor,
                       llr_clipping: float | None = None) -> tuple[Tensor, Tensor]:
    """Variable nodes that pass messages through unchanged (for testing)."""
    return msg_c2v, llr_ch


def _signs(msg: Tensor, mask: Tensor) -> Tensor:
    """The extrinsic sign of every message: the product of the signs of the
    others. A zero counts as positive, and padding is left out."""
    sign = torch.where(msg < 0, -1.0, 1.0).to(msg.dtype) * mask + (1 - mask)
    return sign * sign.prod(-1, keepdim=True)


def cn_update_phi(msg_v2c: Tensor, mask: Tensor,
                  llr_clipping: float | None = None) -> Tensor:
    """Check nodes, exact ("boxplus-phi"): sign(...) * phi(sum of phi(|x|) of
    the others), with phi(x) = -ln tanh(x/2), its own inverse."""

    def phi(x: Tensor) -> Tensor:
        # Clamped so that neither exp overflows nor the difference vanishes.
        lo, hi = {torch.float32: (8.5e-8, 16.635532),
                  torch.float64: (1e-12, 28.324079)}.get(x.dtype, (1e-7, 20.0))
        x = x.clamp(lo, hi)
        return torch.log(torch.exp(x) + 1) - torch.log(torch.exp(x) - 1)

    phis = phi(msg_v2c.abs()) * mask
    out = _signs(msg_v2c, mask) * phi(phis.sum(-1, keepdim=True) - phis) * mask
    return _clip(out, llr_clipping)


def cn_update_tanh(msg_v2c: Tensor, mask: Tensor,
                   llr_clipping: float | None = None) -> Tensor:
    """Check nodes, exact ("boxplus"): 2 atanh(product of tanh(x/2) of the
    others), each extrinsic product as the full product over the node divided
    by the own term."""
    t = torch.tanh(msg_v2c / 2)
    t = torch.where(t == 0, torch.full_like(t, 1e-12), t) * mask + (1 - mask)
    e = (1 / t) * t.prod(-1, keepdim=True)
    e = torch.where(e.abs() < 1e-7, torch.zeros_like(e), e).clamp(-(1 - 1e-7), 1 - 1e-7)
    return _clip(2 * torch.atanh(e) * mask, llr_clipping)


def cn_update_offset_minsum(msg_v2c: Tensor, mask: Tensor, llr_clipping: float | None = None,
                            offset: float = 0.5) -> Tensor:
    """Check nodes, offset min-sum: sign(...) * max(min |x| of the others -
    offset, 0).

    The smallest of the others is the node's minimum, except on the edge that
    holds it, which gets the second smallest; if the minimum is shared by two
    edges, every edge gets the minimum.
    """
    large = 1e6  # stands for "no message" on padding
    a = msg_v2c.abs() * mask + large * (1 - mask)
    smallest = a.min(-1, keepdim=True).values
    # Distances above the minimum (Sionna's arithmetic, kept bit for bit).
    above = (a - smallest) * mask + large * (1 - mask)
    is_min = above == 0
    second = torch.where(is_min, torch.full_like(a, large), above).min(-1, keepdim=True).values
    second = second + smallest
    shared = is_min.sum(-1, keepdim=True) > 1
    others = torch.where(is_min & ~shared, second, smallest)
    out = _signs(msg_v2c, mask) * (others - offset).clamp_min(0) * mask
    return _clip(out, llr_clipping)


def cn_update_minsum(msg_v2c: Tensor, mask: Tensor,
                     llr_clipping: float | None = None) -> Tensor:
    """Check nodes, min-sum: sign(...) * min |x| of the others."""
    return cn_update_offset_minsum(msg_v2c, mask, llr_clipping, offset=0.0)


def cn_update_identity(msg_v2c: Tensor, mask: Tensor,
                       llr_clipping: float | None = None) -> Tensor:
    """Check nodes that pass messages through unchanged (for testing)."""
    return msg_v2c


CN_UPDATES = {"boxplus-phi": cn_update_phi, "boxplus": cn_update_tanh,
              "minsum": cn_update_minsum, "min": cn_update_minsum,
              "offset-minsum": cn_update_offset_minsum, "identity": cn_update_identity}
VN_UPDATES = {"sum": vn_update_sum, "identity": vn_update_identity}
