"""Test vectors for `phy/ofdm/channel_estimation` and `phy/ofdm/equalization`, from Sionna 2.2.1.

Writes:
- `fixtures/phy/ofdm/linear_receiver.npz` (double precision on CPU):
  - `LSChannelEstimator` with `"nn"`, `"lin"`, `"lin_time_avg"`, and
    `NearestNeighborInterpolator(time_avg=True)` on a 2-RX × 2-TX multi-stream
    `ResourceGrid` with guards, DC null, and Kronecker pilots;
  - `LMMSEEqualizer` (`whiten_interference=True` and `False`), `ZFEqualizer`,
    and `MFEqualizer` with inter-cell interference, nonzero `err_var`, and
    non-scalar `no`.
- `fixtures/phy/ofdm/linear_receiver_bler.npz` (single precision on CUDA):
  - End-to-end 2×2 MIMO-OFDM coded link over CDL-A with `LSChannelEstimator`
    (`"lin"`) and `LMMSEEqualizer` (`whiten_interference=True`), 16-QAM,
    rate-1/2 5G LDPC.

    python tools/fixtures/phy/ofdm/linear_receiver.py
"""

from pathlib import Path

import numpy as np
import sionna
import torch
from sionna.phy.channel import OFDMChannel
from sionna.phy.channel.tr38901 import AntennaArray, CDL
from sionna.phy.fec.ldpc import LDPC5GDecoder, LDPC5GEncoder
from sionna.phy.mapping import BinarySource, Demapper, Mapper
from sionna.phy.mimo import StreamManagement
from sionna.phy.ofdm import (
    LMMSEEqualizer,
    LSChannelEstimator,
    MFEqualizer,
    NearestNeighborInterpolator,
    ResourceGrid,
    ResourceGridMapper,
    ZFEqualizer,
)
from sionna.phy.utils import ebnodb2no

OUT = Path(__file__).parents[4] / "fixtures" / "phy" / "ofdm"
VERSION = {"sionna_version": np.str_(sionna.__version__)}


def crandn(shape, gen):
    r = torch.randn(shape, generator=gen, dtype=torch.float64)
    i = torch.randn(shape, generator=gen, dtype=torch.float64)
    return torch.complex(r, i) / np.sqrt(2.0)


def generate_unit_fixtures():
    gen = torch.Generator().manual_seed(302)
    arrays = {}

    batch = 2
    num_rx, num_rx_ant = 2, 4
    num_tx, num_streams = 2, 2
    num_ofdm, fft_size = 14, 32
    gc = (3, 4)  # effective subcarriers = 32 - 1 - 7 = 24 (divisible by 2*2=4)
    pilot_syms = [2, 11]

    rg = ResourceGrid(
        num_ofdm_symbols=num_ofdm,
        fft_size=fft_size,
        subcarrier_spacing=30e3,
        num_tx=num_tx,
        num_streams_per_tx=num_streams,
        cyclic_prefix_length=6,
        num_guard_carriers=gc,
        dc_null=True,
        pilot_pattern="kronecker",
        pilot_ofdm_symbol_indices=pilot_syms,
        precision="double",
        device="cpu",
    )
    assoc = np.array([[1, 0], [0, 1]], dtype=np.int32)
    sm = StreamManagement(assoc, num_streams_per_tx=num_streams)

    # Received grid y: [B, num_rx, num_rx_ant, num_ofdm, fft_size]
    y = crandn((batch, num_rx, num_rx_ant, num_ofdm, fft_size), gen)
    # Non-scalar noise variance [B]
    no_vec = torch.tensor([0.08, 0.25], dtype=torch.float64)

    arrays["assoc"] = assoc
    arrays["pilot_mask"] = rg.pilot_pattern.mask.numpy()
    arrays["pilots"] = rg.pilot_pattern.pilots.numpy()
    arrays["y"] = y.numpy()
    arrays["no_vec"] = no_vec.numpy()

    # 1. LSChannelEstimator with all interpolation modes
    for name, interp in [
        ("nn", "nn"),
        ("lin", "lin"),
        ("lin_time_avg", "lin_time_avg"),
        ("nn_time_avg", NearestNeighborInterpolator(rg.pilot_pattern, time_avg=True, precision="double", device="cpu")),
    ]:
        est = LSChannelEstimator(
            rg, interpolation_type=interp if isinstance(interp, str) else None,
            interpolator=None if isinstance(interp, str) else interp,
            precision="double", device="cpu",
        )
        h_hat, err_var = est(y, no_vec)
        arrays[f"ls_{name}_h"] = h_hat.numpy()
        arrays[f"ls_{name}_ev"] = err_var.numpy()

    # 2. OFDM equalizers (use lin channel estimate + non-trivial err_var)
    h_hat = torch.from_numpy(arrays["ls_lin_h"])
    err_var = torch.from_numpy(arrays["ls_lin_ev"])

    for name, eq in [
        ("lmmse_w", LMMSEEqualizer(rg, sm, whiten_interference=True, precision="double", device="cpu")),
        ("lmmse_nw", LMMSEEqualizer(rg, sm, whiten_interference=False, precision="double", device="cpu")),
        ("zf", ZFEqualizer(rg, sm, precision="double", device="cpu")),
        ("mf", MFEqualizer(rg, sm, precision="double", device="cpu")),
    ]:
        x_hat, no_eff = eq(y, h_hat, err_var, no_vec)
        arrays[f"eq_{name}_x"] = x_hat.numpy()
        arrays[f"eq_{name}_no"] = no_eff.numpy()

    OUT.mkdir(parents=True, exist_ok=True)
    out_path = OUT / "linear_receiver.npz"
    np.savez_compressed(out_path, **VERSION, **arrays)
    size_kb = out_path.stat().st_size / 1024
    print(f"wrote {out_path} ({size_kb:.1f} KB, {len(arrays)} arrays)")


def generate_bler_fixture(ebno_dbs, num_blocks=2000, batch_size=200):
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(303)

    carrier_frequency = 3.5e9
    delay_spread = 100e-9
    speed = 3.0
    num_bits_per_symbol = 4  # 16-QAM
    coderate = 0.5

    rg = ResourceGrid(
        num_ofdm_symbols=14,
        fft_size=64,
        subcarrier_spacing=30e3,
        num_tx=1,
        num_streams_per_tx=2,
        cyclic_prefix_length=6,
        num_guard_carriers=(5, 6),
        dc_null=True,
        pilot_pattern="kronecker",
        pilot_ofdm_symbol_indices=[2, 11],
        precision="single",
        device=device,
    )
    sm = StreamManagement(np.ones((1, 1), dtype=np.int32), num_streams_per_tx=2)

    ut_array = AntennaArray(
        num_rows=1, num_cols=1, polarization="dual", polarization_type="cross",
        antenna_pattern="omni", carrier_frequency=carrier_frequency,
        precision="single", device=device,
    )
    bs_array = AntennaArray(
        num_rows=1, num_cols=1, polarization="dual", polarization_type="cross",
        antenna_pattern="38.901", carrier_frequency=carrier_frequency,
        precision="single", device=device,
    )
    cdl = CDL(
        model="A", delay_spread=delay_spread, carrier_frequency=carrier_frequency,
        ut_array=ut_array, bs_array=bs_array, direction="downlink",
        min_speed=speed, max_speed=speed, precision="single", device=device,
    )

    n = int(rg.num_data_symbols * num_bits_per_symbol)
    k = int(round(n * coderate))

    binary_source = BinarySource(precision="single", device=device)
    encoder = LDPC5GEncoder(k, n, precision="single", device=device)
    decoder = LDPC5GDecoder(encoder, hard_out=True, num_iter=20, precision="single", device=device)
    mapper = Mapper("qam", num_bits_per_symbol, precision="single", device=device)
    rg_mapper = ResourceGridMapper(rg, precision="single", device=device)
    channel = OFDMChannel(cdl, rg, add_awgn=True, normalize_channel=True, return_channel=False,
                          precision="single", device=device)
    ls_est = LSChannelEstimator(rg, interpolation_type="lin", precision="single", device=device)
    lmmse_eq = LMMSEEqualizer(rg, sm, whiten_interference=True, precision="single", device=device)
    demapper = Demapper("app", "qam", num_bits_per_symbol, precision="single", device=device)

    ebno_arr = np.asarray(ebno_dbs, dtype=np.float64)
    bler_arr = np.zeros_like(ebno_arr)
    num_batches = num_blocks // batch_size

    with torch.no_grad():
        for idx, ebno_db in enumerate(ebno_arr):
            no = ebnodb2no(float(ebno_db), num_bits_per_symbol, coderate, rg)
            block_errors = 0
            total_blocks = 0
            for _ in range(num_batches):
                b = binary_source([batch_size, 1, rg.num_streams_per_tx, k])
                c = encoder(b)
                x = mapper(c)
                x_rg = rg_mapper(x)
                y = channel(x_rg, no)
                h_hat, err_var = ls_est(y, no)
                x_hat, no_eff = lmmse_eq(y, h_hat, err_var, no)
                llr = demapper(x_hat, no_eff)
                b_hat = decoder(llr)
                errs = (b != b_hat).any(dim=-1)
                block_errors += int(errs.sum().item())
                total_blocks += errs.numel()
            bler = block_errors / total_blocks
            bler_arr[idx] = bler
            print(f"  Eb/N0 = {ebno_db:5.1f} dB -> BLER = {bler:.4f} ({block_errors}/{total_blocks})")

    out_path = OUT / "linear_receiver_bler.npz"
    np.savez_compressed(
        out_path,
        **VERSION,
        ebno_db=ebno_arr,
        bler=bler_arr,
        num_blocks=np.int64(num_batches * batch_size * rg.num_streams_per_tx),
        k=np.int64(k),
        n=np.int64(n),
    )
    print(f"wrote {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    generate_unit_fixtures()
    # Probe / generate waterfall for 2x2 CDL-A 16-QAM rate-1/2 LS("lin")+LMMSE
    generate_bler_fixture(ebno_dbs=[3.0, 6.0, 9.0, 12.0], num_blocks=2000, batch_size=200)
