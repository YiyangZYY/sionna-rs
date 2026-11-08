"""5G NR physical-layer utilities: MCS tables and transport-block sizing.

Follows `sionna/phy/nr/utils.py` in Sionna 2.2.1 (kind a, plain PyTorch) and
3GPP TS 38.214 Sections 5.1.3.1, 5.1.3.2, and 6.1.4.1. `MCSDecoderNR`,
`TransportBlockNR` and `CodedAWGNChannelNR` implement the interfaces of the
PHY abstraction (`phy/utils/misc.py`) for 5G NR.
"""

from typing import Union

import numpy as np
import torch
from torch import Tensor

from sionna_rs.phy.fec.scrambling import generate_prng_seq
from sionna_rs.phy.utils.misc import MCSDecoder, SingleLinkChannel, TransportBlock

__all__ = [
    "generate_prng_seq",
    "decode_mcs_index",
    "calculate_num_coded_bits",
    "calculate_codeword_bits",
    "calculate_tb_size",
    "MCSDecoderNR",
    "TransportBlockNR",
    "CodedAWGNChannelNR",
]


def _scalar_to_shaped(
    value: Union[int, float, bool, Tensor],
    dtype: torch.dtype,
    shape: list[int],
    device: torch.device | str | None,
) -> Tensor:
    if isinstance(value, Tensor):
        t = value.to(dtype=dtype, device=device)
        if shape and list(t.shape) != shape:
            t = t.expand(shape)
        return t
    t = torch.tensor(value, dtype=dtype, device=device)
    if shape:
        t = t.expand(shape)
    return t


# 3GPP TS 38.214 MCS modulation order tables: [channel_type, table_index, mcs_index]
# channel_type 0 = PUSCH with transform precoding; 1 = PDSCH or no transform precoding.
_MOD_ORDERS_DATA = [
    [  # PUSCH with transform_precoding
        [1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 4, 4, 4, 4, 4, 4, 4, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, -1],
        [1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 4, 4, 4, 4, 4, 4, 4, 4, 6, 6, 6, 6, -1],
        [-1] * 29,
        [-1] * 29,
    ],
    [  # PDSCH | transform_precoding is False
        [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 4, 4, 4, 4, 4, 4, 4, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6],
        [2, 2, 2, 2, 2, 4, 4, 4, 4, 4, 4, 6, 6, 6, 6, 6, 6, 6, 6, 6, 8, 8, 8, 8, 8, 8, 8, 8, -1],
        [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 4, 4, 4, 4, 4, 4, 6, 6, 6, 6, 6, 6, 6, 6],
        [2, 2, 2, 4, 4, 4, 6, 6, 6, 6, 6, 6, 6, 6, 6, 8, 8, 8, 8, 8, 8, 8, 8, 10, 10, 10, 10, -1, -1],
    ],
]

# 3GPP TS 38.214 MCS target code rates (x 1024)
_TARGET_RATES_DATA = [
    [  # PUSCH with transform_precoding
        [240, 314, 193, 251, 308, 379, 449, 526, 602, 679, 340, 378, 434, 490, 553, 616, 658,
         466, 517, 567, 616, 666, 719, 772, 822, 873, 910, 948, -1],
        [60, 80, 100, 128, 156, 198, 120, 157, 193, 251, 308, 379, 449, 526, 602, 679, 378, 434,
         490, 553, 616, 658, 699, 772, 567, 616, 666, 772, -1],
        [-1] * 29,
        [-1] * 29,
    ],
    [  # PDSCH | transform_precoding is False
        [120, 157, 193, 251, 308, 379, 449, 526, 602, 679, 340, 378, 434, 490, 553, 616, 658,
         438, 466, 517, 567, 616, 666, 719, 772, 822, 873, 910, 948],
        [120, 193, 308, 449, 602, 378, 434, 490, 553, 616, 658, 466, 517, 567, 616, 666, 719,
         772, 822, 873, 682.5, 711, 754, 797, 841, 885, 916.5, 948, -1],
        [30, 40, 50, 64, 78, 99, 120, 157, 193, 251, 308, 379, 449, 526, 602, 340, 378, 434,
         490, 553, 616, 438, 466, 517, 567, 616, 666, 719, 772],
        [120, 193, 449, 378, 490, 616, 466, 517, 567, 616, 666, 719, 772, 822, 873, 682.5, 711,
         754, 797, 841, 885, 916.5, 948, 805.5, 853, 900.5, 948, -1, -1],
    ],
]

# 3GPP TS 38.214 Table 5.1.3.2-1
_TAB51321 = [
    -1, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128,
    136, 144, 152, 160, 168, 176, 184, 192, 208, 224, 240, 256,
    272, 288, 304, 320, 336, 352, 368, 384, 408, 432, 456, 480,
    504, 528, 552, 576, 608, 640, 672, 704, 736, 768, 808, 848,
    888, 928, 984, 1032, 1064, 1128, 1160, 1192, 1224, 1256,
    1288, 1320, 1352, 1416, 1480, 1544, 1608, 1672, 1736, 1800,
    1864, 1928, 2024, 2088, 2152, 2216, 2280, 2408, 2472, 2536,
    2600, 2664, 2728, 2792, 2856, 2976, 3104, 3240, 3368, 3496,
    3624, 3752, 3824,
]


def decode_mcs_index(
    mcs_index: Union[int, Tensor],
    table_index: Union[int, Tensor] = 1,
    is_pusch: Union[bool, Tensor] = True,
    transform_precoding: Union[bool, Tensor] = False,
    pi2bpsk: Union[bool, Tensor] = False,
    check_index_validity: bool = True,
    verbose: bool = False,
    device: torch.device | str | None = None,
) -> tuple[Tensor, Tensor]:
    """Return `(modulation_order, target_coderate)` for 5G NR MCS index(es)."""
    if isinstance(mcs_index, Tensor):
        if device is None:
            device = mcs_index.device
        if mcs_index.dtype.is_floating_point and not bool((mcs_index == torch.round(mcs_index)).all()):
            raise ValueError("MCS index must contain integer values")
        mcs_t = mcs_index.to(dtype=torch.int32, device=device)
    else:
        if isinstance(mcs_index, (bool, np.bool_)):
            raise ValueError("MCS index must be an integer")
        if isinstance(mcs_index, (float, np.floating)):
            if not float(mcs_index).is_integer():
                raise ValueError("MCS index must be an integer")
            mcs_val = int(mcs_index)
        elif isinstance(mcs_index, (int, np.integer)):
            mcs_val = int(mcs_index)
        else:
            raise TypeError("mcs_index must be an int, float, NumPy scalar, or Tensor")
        mcs_t = torch.tensor(mcs_val, dtype=torch.int32, device=device)

    shape = list(mcs_t.shape)
    table_t = _scalar_to_shaped(table_index, torch.int32, shape, device)
    is_pusch_t = _scalar_to_shaped(is_pusch, torch.bool, shape, device)
    tp_t = _scalar_to_shaped(transform_precoding, torch.bool, shape, device)
    pi2_t = _scalar_to_shaped(pi2bpsk, torch.bool, shape, device)

    if check_index_validity:
        if not bool((mcs_t >= 0).all()) or not bool((mcs_t <= 28).all()):
            raise ValueError("MCS index must be in [0, 28]")
        if not bool(((table_t >= 1) & (table_t <= 4)).all()):
            raise ValueError("table_index must be in [1, 4]")

    mod_orders = torch.tensor(_MOD_ORDERS_DATA, dtype=torch.int32, device=device)
    target_rates = torch.tensor(_TARGET_RATES_DATA, dtype=torch.float32, device=device)

    channel_type_idx = (~is_pusch_t | ~tp_t).to(torch.int32)
    orig_shape = mcs_t.shape
    mod_sel = mod_orders[channel_type_idx.flatten(), (table_t - 1).flatten(), mcs_t.flatten()]
    rate_sel = target_rates[channel_type_idx.flatten(), (table_t - 1).flatten(), mcs_t.flatten()]
    if len(orig_shape) > 0:
        mod_sel = mod_sel.reshape(orig_shape)
        rate_sel = rate_sel.reshape(orig_shape)

    if check_index_validity and not bool((mod_sel >= 0).all()):
        raise ValueError("Invalid MCS index for the selected table and configuration")

    q = torch.where(pi2_t, 1, 2)
    needs_q = (channel_type_idx == 0) & (
        ((table_t == 1) & (mcs_t < 2)) | ((table_t == 2) & (mcs_t < 6))
    )
    mod_sel = torch.where(needs_q, mod_sel * q, mod_sel)
    rate_sel = torch.where(needs_q, rate_sel / q.to(rate_sel.dtype), rate_sel) / 1024.0

    if verbose:
        print(f"Modulation order: {mod_sel}")
        print(f"Target code rate: {rate_sel}")
    return mod_sel, rate_sel


def calculate_num_coded_bits(
    modulation_order: int,
    num_prbs: int,
    num_ofdm_symbols: int,
    num_dmrs_per_prb: int,
    num_layers: int = 1,
    num_ov: int = 0,
    tb_scaling: float = 1.0,
) -> int:
    """Compute TBS coded-bit budget (with the 38.214 156-RE-per-PRB cap)."""
    if not 1 <= num_ofdm_symbols <= 14:
        raise ValueError("num_ofdm_symbols must be in [1, 14]")
    if not 1 <= num_prbs <= 275:
        raise ValueError("num_prbs must be in [1, 275]")
    if tb_scaling not in (0.25, 0.5, 1.0):
        raise ValueError("tb_scaling must be 0.25, 0.5, or 1.0")
    n_re_per_prb = min(12 * num_ofdm_symbols - num_dmrs_per_prb - num_ov, 156)
    return int(tb_scaling * n_re_per_prb * num_prbs * modulation_order * num_layers)


def calculate_codeword_bits(
    modulation_order: int,
    num_prbs: int,
    num_ofdm_symbols: int,
    num_dmrs_per_prb: int,
    num_layers: int = 1,
    num_ov: int = 0,
) -> int:
    """Compute actual coded bits on the allocated REs (without the 156-RE cap)."""
    if not 1 <= num_ofdm_symbols <= 14:
        raise ValueError("num_ofdm_symbols must be in [1, 14]")
    if not 1 <= num_prbs <= 275:
        raise ValueError("num_prbs must be in [1, 275]")
    n_re_per_prb = 12 * num_ofdm_symbols - num_dmrs_per_prb - num_ov
    return int(n_re_per_prb * num_prbs * modulation_order * num_layers)


def calculate_tb_size(
    modulation_order: Union[int, Tensor],
    target_coderate: Union[float, Tensor],
    target_tb_size: Union[int, Tensor, None] = None,
    num_coded_bits: Union[int, Tensor, None] = None,
    num_prbs: Union[int, Tensor, None] = None,
    num_ofdm_symbols: Union[int, Tensor, None] = None,
    num_dmrs_per_prb: Union[int, Tensor, None] = None,
    num_layers: Union[int, Tensor] = 1,
    num_ov: Union[int, Tensor] = 0,
    tb_scaling: Union[float, Tensor] = 1.0,
    return_cw_length: bool = True,
    verbose: bool = False,
    device: torch.device | str | None = None,
) -> tuple[Tensor, ...]:
    """Compute 5G NR transport-block and code-block sizes (3GPP TS 38.214 5.1.3.2)."""
    if isinstance(modulation_order, Tensor):
        if device is None:
            device = modulation_order.device
        mod_t = modulation_order.to(dtype=torch.int32, device=device)
    else:
        mod_t = torch.tensor(int(modulation_order), dtype=torch.int32, device=device)

    shape = list(mod_t.shape)
    rate_t = _scalar_to_shaped(target_coderate, torch.float32, shape, device)
    layers_t = _scalar_to_shaped(num_layers, torch.int32, shape, device)
    scale_t = _scalar_to_shaped(tb_scaling, torch.float32, shape, device)

    if num_coded_bits is not None:
        coded_t = _scalar_to_shaped(num_coded_bits, torch.int32, shape, device)
    else:
        if num_prbs is None or num_ofdm_symbols is None or num_dmrs_per_prb is None:
            raise ValueError(
                "If num_coded_bits is None, num_prbs, num_ofdm_symbols, and "
                "num_dmrs_per_prb must be specified"
            )
        prbs_t = _scalar_to_shaped(num_prbs, torch.int32, shape, device)
        syms_t = _scalar_to_shaped(num_ofdm_symbols, torch.int32, shape, device)
        dmrs_t = _scalar_to_shaped(num_dmrs_per_prb, torch.int32, shape, device)
        ov_t = _scalar_to_shaped(num_ov, torch.int32, shape, device)
        if not bool(((syms_t >= 1) & (syms_t <= 14)).all()):
            raise ValueError("num_ofdm_symbols must be in [1, 14]")
        if not bool(((prbs_t >= 1) & (prbs_t <= 275)).all()):
            raise ValueError("num_prbs must be in [1, 275]")
        n_re = torch.minimum(12 * syms_t - dmrs_t - ov_t, torch.tensor(156, dtype=torch.int32, device=device))
        coded_t = (scale_t * n_re.float() * prbs_t.float() * mod_t.float() * layers_t.float()).to(torch.int32)

    if target_tb_size is not None:
        target_t = _scalar_to_shaped(target_tb_size, torch.float32, shape, device)
    else:
        target_t = rate_t * coded_t.float()

    # Quantized number of information bits (38.214 Section 5.1.3.2)
    n_small = torch.clamp(torch.floor(torch.log2(torch.clamp(target_t, min=1.0))) - 6.0, min=3.0)
    n_info_q_small = torch.clamp((2.0 ** n_small) * torch.floor(target_t / (2.0 ** n_small)), min=24.0)

    n_large = torch.floor(torch.log2(torch.clamp(target_t - 24.0, min=1.0))) - 5.0
    n_info_q_large = torch.clamp(
        (2.0 ** n_large) * torch.floor((target_t - 24.0) / (2.0 ** n_large) + 0.5),
        min=3840.0,
    )
    n_info_q = torch.where(target_t <= 3824.0, n_info_q_small, n_info_q_large)

    # Number of code blocks
    ones = torch.ones_like(n_info_q, dtype=torch.int32)
    num_cb = torch.where(
        n_info_q <= 3824.0,
        ones,
        torch.where(
            rate_t <= 0.25,
            torch.ceil((n_info_q + 24.0) / 3816.0).to(torch.int32),
            torch.where(
                n_info_q > 8424.0,
                torch.ceil((n_info_q + 24.0) / 8424.0).to(torch.int32),
                ones,
            ),
        ),
    )

    # Transport block size
    tab = torch.tensor(_TAB51321, dtype=torch.int32, device=device)
    idx = torch.clamp(torch.searchsorted(tab, n_info_q.to(torch.int32)), max=len(_TAB51321) - 1)
    tb_small = tab[idx]
    tb_large = (8 * num_cb * torch.ceil((n_info_q + 24.0) / (8.0 * num_cb.float())) - 24).to(torch.int32)
    tb_size = torch.where(n_info_q <= 3824.0, tb_small, tb_large)

    tb_crc_length = torch.where(
        tb_size > 3824,
        torch.tensor(24, dtype=torch.int32, device=device),
        torch.tensor(16, dtype=torch.int32, device=device),
    )
    cb_crc_length = torch.where(
        num_cb > 1,
        torch.tensor(24, dtype=torch.int32, device=device),
        torch.tensor(0, dtype=torch.int32, device=device),
    )
    cb_size = (tb_size + tb_crc_length) // num_cb + cb_crc_length

    if verbose:
        print(f"Info bits per TB: {tb_size}, CB size: {cb_size}, num CBs: {num_cb}")

    if not return_cw_length:
        return tb_size, cb_size, num_cb, tb_crc_length, cb_crc_length

    # Codeword length per code block (38.212 Section 5.4.2.1)
    denom = (layers_t * mod_t * num_cb).float()
    num_last = (coded_t // (layers_t * mod_t)) % num_cb
    cw_last = (layers_t * mod_t * torch.ceil(coded_t.float() / denom)).to(torch.int32)
    num_first = num_cb - num_last
    cw_first = (layers_t * mod_t * torch.floor(coded_t.float() / denom)).to(torch.int32)

    orig_shape = tb_size.shape
    num_first_f = num_first.flatten()
    cw_first_f = cw_first.flatten()
    cw_last_f = cw_last.flatten()
    num_cb_f = num_cb.flatten()

    max_num_cb = int(num_cb_f.max().item())
    r = torch.arange(max_num_cb, device=device).unsqueeze(0)
    cw_length = torch.where(
        r < num_first_f.unsqueeze(1),
        cw_first_f.unsqueeze(1),
        torch.where(
            r < num_cb_f.unsqueeze(1),
            cw_last_f.unsqueeze(1),
            torch.zeros(1, dtype=torch.int32, device=device),
        ),
    )
    if len(orig_shape) > 0:
        cw_length = cw_length.reshape(list(orig_shape) + [max_num_cb])
    else:
        cw_length = cw_length.squeeze(0)

    return tb_size, cb_size, num_cb, tb_crc_length, cb_crc_length, cw_length


class MCSDecoderNR(MCSDecoder):
    """`decode_mcs_index` as an `MCSDecoder`. `mcs_category` is 0 for the
    PUSCH and 1 for the PDSCH, a number or a tensor; `transform_precoding`
    and `pi2bpsk` (PUSCH only) may be passed as keywords."""

    def __init__(self, device: torch.device | str | None = None):
        super().__init__()
        self.device = device

    def forward(self, mcs_index, mcs_table_index, mcs_category, check_index_validity=True,
                transform_precoding=False, pi2bpsk=False, verbose=False,
                **kwargs) -> tuple[Tensor, Tensor]:
        if isinstance(mcs_category, Tensor):
            if not bool(((mcs_category == 0) | (mcs_category == 1)).all()):
                raise ValueError("mcs_category must contain values in {0, 1}")
        elif mcs_category not in (0, 1):
            raise ValueError("mcs_category must be 0 (PUSCH) or 1 (PDSCH)")
        return decode_mcs_index(mcs_index, table_index=mcs_table_index,
                                is_pusch=mcs_category == 0,
                                transform_precoding=transform_precoding, pi2bpsk=pi2bpsk,
                                check_index_validity=check_index_validity, verbose=verbose,
                                device=self.device)


class TransportBlockNR(TransportBlock):
    """`calculate_tb_size` as a `TransportBlock`."""

    def __init__(self, device: torch.device | str | None = None):
        super().__init__()
        self.device = device

    def transport_block_size(self, modulation_order, target_coderate, num_coded_bits,
                             **kwargs) -> tuple[Tensor, Tensor, Tensor]:
        """`(tb_size, cb_size, num_cb)`."""
        tb_size, cb_size, num_cb, *_ = calculate_tb_size(
            modulation_order, target_coderate, num_coded_bits=num_coded_bits, tb_scaling=1.0,
            return_cw_length=False, verbose=False, device=self.device)
        return tb_size, cb_size, num_cb

    def forward(self, modulation_order, target_coderate, num_coded_bits,
                **kwargs) -> tuple[Tensor, Tensor]:
        _, cb_size, num_cb = self.transport_block_size(modulation_order, target_coderate,
                                                       num_coded_bits)
        return cb_size, num_cb


class CodedAWGNChannelNR(SingleLinkChannel):
    """A 5G NR coded link over AWGN: random bits, `LDPC5GEncoder` (with the
    output interleaver), QAM, AWGN at `ebno_db`, APP demapping and
    `LDPC5GDecoder`. Extra keywords go to the decoder.

    :param generator: for the bits and the noise.
    """

    def __init__(self, num_bits_per_symbol: int | None = None, num_info_bits: int | None = None,
                 target_coderate: float | None = None, num_iter_decoder: int = 20,
                 cn_update_decoder: str = "boxplus-phi", dtype: torch.dtype = torch.float32,
                 device: torch.device | str | None = None,
                 generator: torch.Generator | None = None, **kwargs):
        super().__init__(num_bits_per_symbol, num_info_bits, target_coderate, dtype=dtype,
                         device=device)
        self.num_iter_decoder = num_iter_decoder
        self.cn_update_decoder = cn_update_decoder
        self.generator = generator
        self._kwargs = kwargs

    def forward(self, batch_size: int, ebno_db: float) -> tuple[Tensor, Tensor]:
        from sionna_rs.phy.channel import AWGN
        from sionna_rs.phy.fec.ldpc import LDPC5GDecoder, LDPC5GEncoder
        from sionna_rs.phy.mapping import BinarySource, Constellation, Demapper, Mapper
        from sionna_rs.phy.utils.misc import ebnodb2no

        m, dev = self.num_bits_per_symbol, self.device
        cdtype = torch.complex128 if self.dtype == torch.float64 else torch.complex64
        constellation = Constellation("qam", m, dtype=cdtype, device=dev)
        encoder = LDPC5GEncoder(self.num_info_bits, int(self.num_coded_bits),
                                num_bits_per_symbol=m, device=dev)
        decoder = LDPC5GDecoder(encoder, hard_out=True, num_iter=self.num_iter_decoder,
                                cn_update=self.cn_update_decoder, device=dev, **self._kwargs)
        no = ebnodb2no(ebno_db, num_bits_per_symbol=m, coderate=self.target_coderate,
                       dtype=self.dtype, device=dev)
        bits = BinarySource(dtype=self.dtype, device=dev, generator=self.generator)(
            [batch_size, self.num_info_bits])
        x = Mapper(constellation=constellation, dtype=cdtype, device=dev)(encoder(bits))
        y = AWGN(generator=self.generator)(x, no)
        llr = Demapper("app", constellation=constellation, dtype=cdtype, device=dev)(y, no)
        return bits, decoder(llr)
