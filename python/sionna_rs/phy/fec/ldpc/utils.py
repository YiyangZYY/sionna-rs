"""Callbacks for the BP decoder: EXIT analysis, decoding statistics and
weighted BP.

Follows `sionna/phy/fec/ldpc/utils.py` in Sionna 2.2.1 (kind py). A callback
is a function `f(msg, it, ...) -> msg` passed to `LDPCBPDecoder` as a
`v2c_callbacks` or `c2v_callbacks` entry; it sees each node's messages as
`[batch, num_nodes, max_degree]` LLRs, padded with zeros. A decoder with
callbacks decodes in PyTorch (the engine has no hooks).

- `EXITCallback` (ten Brink, 2001): the mutual information between the
  messages and the all-zero codeword at each iteration,
  `I = 1 - E[log2(1 + exp(-m))]` over the non-padding messages.
- `DecoderStatisticsCallback`: how many codewords satisfy every check node
  at each iteration, i.e. where all messages into each check node multiply
  to a positive sign.
- `WeightedBPCallback` (Nachmani et al., 2016): one trainable weight per edge,
  multiplying that edge's messages.

**Sionna 2.2.1 bug:** its `WeightedBPCallback` orders each check node's
weights by variable node, while its decoder orders that node's messages
otherwise, so as a c2v callback each weight lands on another edge of the
same check node. Here an edge has one weight in both directions.
"""

import torch
from torch import Tensor, nn

from sionna_rs.phy.fec.ldpc.decoding import edges
from sionna_rs.phy.fec.ldpc.sparse_rows import padded_rows

__all__ = ["EXITCallback", "DecoderStatisticsCallback", "WeightedBPCallback"]


class EXITCallback(nn.Module):
    """Accumulates the mutual information of the messages per iteration.

    For EXIT charts, decode the all-zero codeword: the information is then
    measured against the bit value 0 (a positive LLR). Use it as a
    `v2c_callbacks` entry; iteration 0 is the channel input.

    :param num_iter: the decoder's iterations.
    """

    def __init__(self, num_iter: int, device: torch.device | str | None = None):
        super().__init__()
        self.register_buffer("_mi", torch.zeros(num_iter + 1, dtype=torch.float64, device=device))
        self.register_buffer("_num_samples",
                             torch.zeros(num_iter + 1, dtype=torch.int64, device=device))

    @property
    def mi(self) -> Tensor:
        """The mean mutual information at each iteration, `[num_iter + 1]`."""
        return self._mi / self._num_samples.to(torch.float64)

    def __call__(self, msg: Tensor, it: int, *args, **kwargs) -> Tensor:
        flat = msg.reshape(-1)
        real = flat != 0  # padding is exactly zero
        bits = torch.log2(1.0 + torch.exp(torch.clamp(-flat, -100.0, 100.0)))
        count = real.sum()
        mean = (bits * real).sum() / count.clamp_min(1)
        self._mi[it] += torch.where(count > 0, 1.0 - mean, torch.zeros_like(mean))
        self._num_samples[it] += 1
        return msg


class DecoderStatisticsCallback(nn.Module):
    """Counts the codewords that satisfy all checks, per iteration.

    Use it as a `c2v_callbacks` entry, where it sees the messages into the
    check nodes.

    :param num_iter: the decoder's iterations.
    """

    def __init__(self, num_iter: int, device: torch.device | str | None = None):
        super().__init__()
        self._num_iter = num_iter
        self._device = device
        self.reset_stats()

    def reset_stats(self) -> None:
        self.register_buffer("_num_samples",
                             torch.zeros(self._num_iter, dtype=torch.int64, device=self._device))
        self.register_buffer("_decoded_samples",
                             torch.zeros(self._num_iter, dtype=torch.int64, device=self._device))

    @property
    def num_samples(self) -> Tensor:
        return self._num_samples

    @property
    def num_decoded_cws(self) -> Tensor:
        return self._decoded_samples

    @property
    def success_rate(self) -> Tensor:
        """The fraction of codewords decoded at each iteration."""
        return self._decoded_samples.to(torch.float64) / self._num_samples.to(torch.float64)

    @property
    def avg_number_iterations(self) -> Tensor:
        """Iterations per codeword, counting an iteration until it is decoded."""
        samples = self._num_samples.to(torch.float64)
        active = samples - self._decoded_samples.to(torch.float64)
        return active.sum() / samples[0]

    def __call__(self, msg: Tensor, it: int, *args, **kwargs) -> Tensor:
        sign = torch.sign(msg)
        sign = torch.where(sign == 0, torch.ones_like(sign), sign)  # padding counts as +
        decoded = (sign.prod(dim=2) > 0).all(dim=1)
        if it < self._num_iter:
            self._num_samples[it] += msg.shape[0]
            self._decoded_samples[it] += decoded.sum()
        return msg


class WeightedBPCallback(nn.Module):
    """Multiplies each edge's messages by a trainable weight (initially 1).

    Takes the decoder's flat `[batch, num_edges]` messages directly, or, given
    the parity-check matrix, its padded per-node views (`[batch, num_vns,
    max_vn_degree]` or `[batch, num_cns, max_cn_degree]`). The edges are
    numbered as `LDPCBPDecoder` numbers them, by variable node then check
    node, so weights trained here line up with its state.

    :param num_edges: the number of ones in the parity-check matrix.
    :param pcm: the parity-check matrix, needed for the per-node views.
    """

    def __init__(self, num_edges: int, pcm=None, dtype: torch.dtype = torch.float32,
                 device: torch.device | str | None = None):
        super().__init__()
        self._edge_weights = nn.Parameter(torch.ones(num_edges, dtype=dtype, device=device))
        self._has_pcm = pcm is not None
        if self._has_pcm:
            cn, vn, self._num_cns, self._num_vns = edges(pcm)
            if len(cn) != num_edges:
                raise ValueError(f"pcm has {len(cn)} edges, not num_edges={num_edges}")
            ids = torch.arange(num_edges)
            # Padding points at edge 0; its message there is 0, so any weight does.
            for name, node, count in (("cn", cn, self._num_cns), ("vn", vn, self._num_vns)):
                self.register_buffer(f"_{name}_gather_idx",
                                     padded_rows(node, ids, count, 0).to(device))

    @property
    def weights(self) -> Tensor:
        return self._edge_weights

    def show_weights(self, size: float = 7) -> None:
        """A histogram of the weights (needs matplotlib)."""
        import matplotlib.pyplot as plt
        plt.figure(figsize=(size, size))
        plt.hist(self._edge_weights.detach().cpu().numpy(), density=True, bins=20, align="mid")
        plt.xlabel("weight value")
        plt.ylabel("density")
        plt.grid(True, which="both", axis="both")
        plt.title("Weight Distribution")

    def __call__(self, msg: Tensor, *args, **kwargs) -> Tensor:
        if msg.dim() == 2:
            return msg * self._edge_weights
        if msg.dim() == 3 and self._has_pcm:
            nodes, width = msg.shape[1:]
            for name, count in (("vn", self._num_vns), ("cn", self._num_cns)):
                index = getattr(self, f"_{name}_gather_idx")
                if nodes == count and width == index.shape[1]:
                    return msg * self._edge_weights[index].unsqueeze(0)
        return msg
