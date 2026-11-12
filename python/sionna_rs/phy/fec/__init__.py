"""Forward error correction, mirroring `sionna.phy.fec`."""

from sionna_rs.phy.fec import conv, ldpc, linear, polar, turbo
from sionna_rs.phy.fec.coding import (
    alist2mat,
    generate_reg_ldpc,
    gm2pcm,
    load_alist,
    load_parity_check_examples,
    make_systematic,
    pcm2gm,
    verify_gm_pcm,
)
from sionna_rs.phy.fec.conv import BCJRDecoder, ConvEncoder, Trellis, ViterbiDecoder
from sionna_rs.phy.fec.crc import CRCDecoder, CRCEncoder
from sionna_rs.phy.fec.interleaving import (
    Deinterleaver,
    RandomInterleaver,
    RowColumnInterleaver,
    Turbo3GPPInterleaver,
)
from sionna_rs.phy.fec.ldpc import (
    DecoderStatisticsCallback,
    EXITCallback,
    LDPC5GDecoder,
    LDPC5GEncoder,
    LDPCBPDecoder,
    WeightedBPCallback,
)
from sionna_rs.phy.fec.linear import LinearEncoder, OSDecoder
from sionna_rs.phy.fec.plotting import get_exit_analytic, plot_exit_chart, plot_trajectory
from sionna_rs.phy.fec.polar import (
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
from sionna_rs.phy.fec.scrambling import Descrambler, Scrambler, TB5GScrambler, generate_prng_seq
from sionna_rs.phy.fec.turbo import TurboDecoder, TurboEncoder
from sionna_rs.phy.fec.utils import (
    GaussianPriorSource,
    bin2int,
    int2bin,
    int_mod_2,
    j_fun,
    j_fun_inv,
    llr2mi,
)

__all__ = [
    "BCJRDecoder",
    "CRCDecoder",
    "CRCEncoder",
    "ConvEncoder",
    "DecoderStatisticsCallback",
    "Deinterleaver",
    "Descrambler",
    "EXITCallback",
    "GaussianPriorSource",
    "LDPC5GDecoder",
    "LDPC5GEncoder",
    "LDPCBPDecoder",
    "LinearEncoder",
    "OSDecoder",
    "Polar5GDecoder",
    "Polar5GEncoder",
    "PolarBPDecoder",
    "PolarEncoder",
    "PolarSCDecoder",
    "PolarSCLDecoder",
    "RandomInterleaver",
    "RowColumnInterleaver",
    "Scrambler",
    "TB5GScrambler",
    "Trellis",
    "Turbo3GPPInterleaver",
    "TurboDecoder",
    "TurboEncoder",
    "ViterbiDecoder",
    "WeightedBPCallback",
    "alist2mat",
    "bin2int",
    "conv",
    "generate_5g_ranking",
    "generate_dense_polar",
    "generate_polar_transform_mat",
    "generate_prng_seq",
    "generate_reg_ldpc",
    "generate_rm_code",
    "get_exit_analytic",
    "gm2pcm",
    "int2bin",
    "int_mod_2",
    "j_fun",
    "j_fun_inv",
    "ldpc",
    "linear",
    "llr2mi",
    "load_alist",
    "load_parity_check_examples",
    "make_systematic",
    "pcm2gm",
    "plot_exit_chart",
    "plot_trajectory",
    "polar",
    "turbo",
    "verify_gm_pcm",
]
