"""Fused coded-OFDM link over 3GPP TDL (kind c).

Combines a 5G FEC encoder (`LDPC5GEncoder` or `Polar5GEncoder`, or uncoded),
a `ResourceGrid` + `TDL` frequency-domain channel (`cir_to_ofdm_channel` on the
data resource elements only), the fused `map -> h * x + Philox AWGN -> coherent
demap` Rust/CUDA kernel, and the matching Rust/CUDA FEC decoder.

Because QAM mapping, resource-grid placement, fading, AWGN, equalization, and
soft demapping all collapse into one kernel launch (with zero intermediate
symbol/noise/equalized DRAM traffic), the link avoids the per-op launch and
memory overhead of composing seven separate blocks.
"""

import torch
from torch import Tensor, nn

from sionna_rs._ops.links import coded_ofdm as fused_ofdm
from sionna_rs.links._source import draw_bits
from sionna_rs.phy.channel import cir_to_ofdm_channel, subcarrier_frequencies
from sionna_rs.phy.channel.tr38901 import TDL
from sionna_rs.phy.fec.ldpc import LDPC5GDecoder, LDPC5GEncoder
from sionna_rs.phy.fec.polar import Polar5GDecoder, Polar5GEncoder
from sionna_rs.phy.mapping import Constellation
from sionna_rs.phy.ofdm import ResourceGrid


def ebno_db_to_no_ofdm(ebno_db: float, num_bits_per_symbol: int, coderate: float,
                       resource_grid: ResourceGrid) -> float:
    """Noise variance `N0` matching Sionna's `ebnodb2no(..., resource_grid=rg)`."""
    ebno = 10.0 ** (ebno_db / 10.0)
    cp_overhead = resource_grid.cyclic_prefix_length / resource_grid.fft_size
    num_syms = (
        resource_grid.num_ofdm_symbols
        * (1.0 + cp_overhead)
        * resource_grid.num_effective_subcarriers
    )
    es = (num_syms / resource_grid.num_data_symbols) / resource_grid.num_streams_per_tx
    return es / (ebno * coderate * num_bits_per_symbol)


class CodedOFDMLink(nn.Module):
    """End-to-end SISO coded-OFDM link over 3GPP TDL with perfect CSI.

    :param resource_grid: a single-TX, single-stream `ResourceGrid`.
    :param tdl: a `TDL` channel model (1 TX ant, 1 RX ant).
    :param num_bits_per_symbol: QAM order (2=QPSK, 4=16-QAM, 6=64-QAM, 8=256-QAM).
    :param coderate: target FEC code rate (`k = round(n * coderate)`), ignored
        when `fec=None` or `k` is given explicitly.
    :param k: optional explicit information-bit length per codeword.
    :param fec: `"ldpc"`, `"polar"`, or `None` (uncoded).
    :param demapping_method: `"app"` or `"maxlog"`.
    :param num_iter: decoder iterations (LDPC or Polar BP).
    :param cn_update: LDPC check-node rule (`"boxplus-phi"`, `"minsum"`, ...).
    :param normalize_channel: normalize `h_freq` to unit average energy per RE.
    """

    def __init__(self, resource_grid: ResourceGrid, tdl: TDL,
                 num_bits_per_symbol: int = 4, coderate: float = 0.5,
                 k: int | None = None, fec: str | None = "ldpc",
                 demapping_method: str = "app", num_iter: int = 20,
                 polar_dec_type: str = "SCL", list_size: int = 8,
                 cn_update: str = "boxplus-phi", normalize_channel: bool = False,
                 device: torch.device | str | None = None):
        super().__init__()
        if resource_grid.num_tx != 1 or resource_grid.num_streams_per_tx != 1:
            raise ValueError("CodedOFDMLink supports single-TX, single-stream resource grids.")
        self.rg = resource_grid
        self.tdl = tdl
        self.num_bits_per_symbol = int(num_bits_per_symbol)
        self.num_symbols = resource_grid.num_data_symbols
        if self.num_symbols == 0:
            raise ValueError("CodedOFDMLink requires at least one data resource element.")
        self.n = self.num_symbols * self.num_bits_per_symbol
        self.k = self.n if fec is None else (int(round(self.n * coderate)) if k is None else int(k))
        self.coderate = 1.0 if fec is None else self.k / self.n
        self.fec = fec
        self.demapping_method = demapping_method
        self.normalize_channel = bool(normalize_channel)
        self.device = torch.device("cpu" if device is None else device)
        self._sampling_frequency = 1.0 / resource_grid.ofdm_symbol_duration

        const = Constellation("qam", self.num_bits_per_symbol, device=self.device)
        self.register_buffer("_points", torch.view_as_real(const.points).contiguous())

        # Evaluate TDL frequency response only on effective subcarriers (or all
        # subcarriers if normalize_channel=True, to match Sionna's mean over fft_size).
        all_freqs = subcarrier_frequencies(
            resource_grid.fft_size, resource_grid.subcarrier_spacing,
            dtype=torch.float32, device=self.device,
        )
        rg_type = resource_grid.build_type_grid().reshape(-1).to(self.device)
        if self.normalize_channel:
            self.register_buffer("_freqs", all_freqs, persistent=False)
            data_ind = torch.nonzero(rg_type == 0, as_tuple=False).squeeze(-1)
        else:
            eff_sc = torch.as_tensor(resource_grid.effective_subcarrier_ind,
                                     dtype=torch.int64, device=self.device)
            self.register_buffer("_freqs", all_freqs.index_select(0, eff_sc), persistent=False)
            eff_mask = resource_grid.pilot_pattern.mask.reshape(-1).to(self.device)
            data_ind = torch.nonzero(eff_mask == 0, as_tuple=False).squeeze(-1)
        self.register_buffer("_data_ind", data_ind, persistent=False)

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
            self.encoder, self.decoder = None, None
        else:
            raise ValueError(f"fec must be 'ldpc', 'polar', or None, got {fec!r}")

    @torch.no_grad()
    def forward(self, batch_size: int, ebno_db: float, seed: int | None = None,
                offset: int = 0) -> tuple[Tensor, Tensor]:
        """Simulates `batch_size` OFDM slots at `ebno_db` and returns `(u, u_hat)`.

        By default each call draws a fresh seed from PyTorch's CPU generator.
        Explicit `seed` and `offset` select the source bits and AWGN. The TDL
        draws fading from its own generator (or the device's default generator).
        """
        u, seed = draw_bits(batch_size, self.k, seed, offset, self._points.device)
        c = u if self.encoder is None else self.encoder(u)

        a, tau = self.tdl(batch_size, self.rg.num_ofdm_symbols, self._sampling_frequency)
        if a.shape[1:5] != (1, 1, 1, 1):
            raise ValueError("CodedOFDMLink requires a SISO channel with one TX and one RX antenna.")
        if a.device != c.device:
            raise ValueError("TDL and coded bits must be on the same device.")
        h_freq = cir_to_ofdm_channel(self._freqs, a, tau, normalize=self.normalize_channel)
        # [B, 1, 1, 1, 1, S, F_sel] -> [B, S * F_sel] -> select data REs -> [B * num_symbols]
        h_flat = h_freq.reshape(batch_size, -1)
        if self._data_ind.numel() == h_flat.shape[1]:
            h_data = h_flat.reshape(-1)
        else:
            h_data = h_flat.index_select(1, self._data_ind).reshape(-1)

        no = ebno_db_to_no_ofdm(ebno_db, self.num_bits_per_symbol, self.coderate, self.rg)
        c_syms = c.reshape(batch_size * self.num_symbols, self.num_bits_per_symbol)
        llr = fused_ofdm.map_fading_awgn_demap(
            c_syms, self._points, h_data, no, seed=seed, offset=offset,
            method=self.demapping_method,
        ).reshape(batch_size, self.n)
        u_hat = (llr >= 0).to(u.dtype) if self.decoder is None else self.decoder(llr)
        return u, u_hat
