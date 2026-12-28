"""Fused coded-QAM link over AWGN or Rayleigh fading (kind c).

Combines a 5G FEC encoder (`LDPC5GEncoder` or `Polar5GEncoder`, or uncoded),
the fused `map -> Philox channel -> demap` engine kernel, and the matching
Rust/CUDA FEC decoder into one Monte Carlo simulation link.

Over Rayleigh, every symbol gets its own i.i.d. `CN(0, 1)` gain (fast fading,
as Sionna's `FlatFadingChannel` with one antenna gives), and the receiver knows
it. `Eb/N0` is the average over the fading, since `E[|h|^2] = 1`.
"""

import torch
from torch import Tensor, nn

from sionna_rs._ops.links import coded_qam as fused_channel
from sionna_rs.links._source import draw_bits
from sionna_rs.phy.fec.ldpc import LDPC5GDecoder, LDPC5GEncoder
from sionna_rs.phy.fec.polar import Polar5GDecoder, Polar5GEncoder
from sionna_rs.phy.mapping import Constellation


def ebno_db_to_no(ebno_db: float, num_bits_per_symbol: int, coderate: float = 1.0) -> float:
    """Noise variance `N0` for unit-energy symbols at `Eb/N0` (dB)."""
    ebno = 10.0 ** (ebno_db / 10.0)
    return 1.0 / (ebno * num_bits_per_symbol * coderate)


class CodedQAMLink(nn.Module):
    """End-to-end coded-QAM link for BER/BLER Monte Carlo runs.

    :param k: information bits per codeword.
    :param n: coded bits per codeword (must be a multiple of `num_bits_per_symbol`).
    :param num_bits_per_symbol: QAM order (2=QPSK, 4=16-QAM, 6=64-QAM, 8=256-QAM).
    :param fec: `"ldpc"` (5G NR LDPC), `"polar"` (5G NR Polar), or `None` (uncoded).
    :param demapping_method: `"app"` or `"maxlog"`.
    :param num_iter: decoder iterations (LDPC or Polar BP).
    :param polar_dec_type: `"SC"`, `"SCL"`, or `"BP"` when `fec="polar"`.
    :param list_size: list size when `fec="polar"` and `polar_dec_type="SCL"`.
    :param cn_update: LDPC check-node rule (`"boxplus-phi"`, `"minsum"`, ...).
    :param channel: `"awgn"` or `"rayleigh"`.
    """

    def __init__(self, k: int, n: int, num_bits_per_symbol: int = 4,
                 fec: str | None = "ldpc", demapping_method: str = "app",
                 num_iter: int = 20, polar_dec_type: str = "SCL", list_size: int = 8,
                 cn_update: str = "boxplus-phi", channel: str = "awgn",
                 device: torch.device | str | None = None):
        super().__init__()
        if k <= 0 or n <= 0 or num_bits_per_symbol <= 0:
            raise ValueError("k, n and num_bits_per_symbol must be positive.")
        if n % num_bits_per_symbol != 0:
            raise ValueError(f"n={n} must be divisible by num_bits_per_symbol={num_bits_per_symbol}")
        self.k, self.n = int(k), int(n)
        self.num_bits_per_symbol = int(num_bits_per_symbol)
        self.num_symbols = self.n // self.num_bits_per_symbol
        self.coderate = 1.0 if fec is None else self.k / self.n
        self.fec = fec
        self.demapping_method = demapping_method
        if channel not in fused_channel.CHANNELS:
            raise ValueError(f"channel must be one of {fused_channel.CHANNELS}, got {channel!r}")
        self.channel = channel
        self.device = torch.device("cpu" if device is None else device)
        self._decoder_config = (num_iter, polar_dec_type, list_size, cn_update)

        const = Constellation("qam", self.num_bits_per_symbol, device=self.device)
        self.register_buffer("_points", torch.view_as_real(const.points).contiguous())

        if fec == "ldpc":
            self.encoder = LDPC5GEncoder(self.k, self.n, device=self.device)
            self.decoder = LDPC5GDecoder(self.encoder, cn_update=cn_update, num_iter=num_iter,
                                         hard_out=True, device=self.device)
        elif fec == "polar":
            self.encoder = Polar5GEncoder(self.k, self.n, device=self.device)
            self.decoder = Polar5GDecoder(self.encoder, dec_type=polar_dec_type,
                                          list_size=list_size, num_iter=num_iter,
                                          device=self.device)
        elif fec is None:
            if self.k != self.n:
                raise ValueError(f"uncoded link requires k == n, got k={k}, n={n}")
            self.encoder, self.decoder = None, None
        else:
            raise ValueError(f"fec must be 'ldpc', 'polar', or None, got {fec!r}")

    def _sweep_config(self) -> dict:
        """Parameters that must agree to resume a standard coded-QAM sweep."""
        return dict(link="CodedQAMLink", k=self.k, n=self.n, bits=self.num_bits_per_symbol,
                    fec=self.fec, channel=self.channel, demapper=self.demapping_method,
                    decoder=self._decoder_config, device=str(self._points.device))

    @torch.no_grad()
    def forward(self, batch_size: int, ebno_db: float, seed: int | None = None,
                offset: int = 0) -> tuple[Tensor, Tensor]:
        """Simulates `batch_size` blocks at `ebno_db` and returns `(u, u_hat)`.

        By default each call draws a fresh seed from PyTorch's CPU generator.
        Use `torch.manual_seed` to reproduce a sweep, or supply `seed` and
        `offset` to replay a particular batch of bits, noise and fading.
        """
        u, seed = draw_bits(batch_size, self.k, seed, offset, self._points.device)
        c = u if self.encoder is None else self.encoder(u)
        no = ebno_db_to_no(ebno_db, self.num_bits_per_symbol, self.coderate)
        c_syms = c.reshape(batch_size * self.num_symbols, self.num_bits_per_symbol)
        llr = fused_channel.map_channel_demap(
            c_syms, self._points, no, seed=seed, offset=offset, method=self.demapping_method,
            channel=self.channel,
        ).reshape(batch_size, self.n)
        u_hat = (llr >= 0).to(u.dtype) if self.decoder is None else self.decoder(llr)
        return u, u_hat


@torch.no_grad()
def simulate_ber(link: CodedQAMLink, ebno_dbs: list[float], batch_size: int,
                 max_mc_iter: int, num_target_block_errors: int | None = None,
                 seed: int = 0) -> tuple[Tensor, Tensor]:
    """Monte Carlo BER and BLER sweep over `ebno_dbs`."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")
    if max_mc_iter <= 0:
        raise ValueError("max_mc_iter must be positive.")
    if num_target_block_errors is not None and num_target_block_errors <= 0:
        raise ValueError("num_target_block_errors must be positive or None.")
    bers, blers = [], []
    offset = 0
    for ebno_db in ebno_dbs:
        bit_err, blk_err, total_bits, total_blks = 0, 0, 0, 0
        for _ in range(max_mc_iter):
            u, u_hat = link(batch_size, ebno_db, seed=seed, offset=offset)
            offset += batch_size * link.num_symbols
            errs = (u != u_hat)
            bit_err += int(errs.sum().item())
            blk_err += int(errs.any(dim=-1).sum().item())
            total_bits += u.numel()
            total_blks += batch_size
            if num_target_block_errors is not None and blk_err >= num_target_block_errors:
                break
        bers.append(bit_err / total_bits)
        blers.append(blk_err / total_blks)
    return torch.tensor(bers, dtype=torch.float64), torch.tensor(blers, dtype=torch.float64)
