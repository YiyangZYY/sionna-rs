"""Test vectors for `phy/ofdm/precoding` and `LMMSEChannelEstimator` +
`tdl_freq_cov_mat` / `tdl_time_cov_mat`, from Sionna 2.2.1.

Writes `fixtures/phy/ofdm/precoding_and_lmmse.npz` in double precision on CPU.

    python tools/fixtures/phy/ofdm/precoding_and_lmmse.py
"""

from pathlib import Path

import numpy as np
import sionna
import torch
from sionna.phy.mimo import StreamManagement
from sionna.phy.ofdm import (
    CBFPrecodedChannel,
    EyePrecodedChannel,
    LMMSEChannelEstimator,
    RZFPrecodedChannel,
    RZFPrecoder,
    ResourceGrid,
    tdl_freq_cov_mat,
    tdl_time_cov_mat,
)

OUT = Path(__file__).parents[4] / "fixtures" / "phy" / "ofdm"
VERSION = {"sionna_version": np.str_(sionna.__version__)}


def crandn(shape, gen):
    r = torch.randn(shape, generator=gen, dtype=torch.float64)
    i = torch.randn(shape, generator=gen, dtype=torch.float64)
    return torch.complex(r, i) / np.sqrt(2.0)


def main():
    gen = torch.Generator().manual_seed(308)
    arrays = {}

    # 1. OFDM Precoding: 2 TX, 4 RX (2 RX per TX), 2 RX ant/RX -> 4 streams/TX, 8 TX ant/TX
    batch = 2
    num_tx, num_rx_per_tx = 2, 2
    num_rx = num_tx * num_rx_per_tx
    num_rx_ant = 2
    num_streams_per_tx = num_rx_per_tx * num_rx_ant  # 4
    num_tx_ant = 8
    num_ofdm, fft_size = 4, 12
    gc = (1, 2)

    assoc = np.zeros((num_rx, num_tx), dtype=np.int32)
    for j in range(num_tx):
        assoc[j * num_rx_per_tx : (j + 1) * num_rx_per_tx, j] = 1
    sm = StreamManagement(assoc, num_streams_per_tx)
    rg = ResourceGrid(
        num_ofdm_symbols=num_ofdm,
        fft_size=fft_size,
        subcarrier_spacing=30e3,
        num_tx=num_tx,
        num_streams_per_tx=num_streams_per_tx,
        cyclic_prefix_length=4,
        num_guard_carriers=gc,
        dc_null=True,
        precision="double",
        device="cpu",
    )

    x_rg = crandn((batch, num_tx, num_streams_per_tx, num_ofdm, fft_size), gen)
    h_pc = crandn((batch, num_rx, num_rx_ant, num_tx, num_tx_ant, num_ofdm, fft_size), gen)
    h_hat_pc = h_pc + 0.1 * crandn(h_pc.shape, gen)
    tx_power = torch.rand((batch, num_tx, num_streams_per_tx, num_ofdm, fft_size), generator=gen, dtype=torch.float64) + 0.2

    arrays["pc_assoc"] = assoc
    arrays["pc_x"] = x_rg.numpy()
    arrays["pc_h"] = h_pc.numpy()
    arrays["pc_h_hat"] = h_hat_pc.numpy()
    arrays["pc_tx_power"] = tx_power.numpy()

    rzf_p = RZFPrecoder(rg, sm, return_effective_channel=True, precision="double", device="cpu")
    xp, heff_rzf = rzf_p(x_rg, h_pc, alpha=0.25)
    arrays["rzf_x"] = xp.numpy()
    arrays["rzf_heff"] = heff_rzf.numpy()

    rzf_ch = RZFPrecodedChannel(rg, sm, precision="double", device="cpu")
    arrays["rzf_ch_heff"] = rzf_ch(h_pc, tx_power, h_hat=h_hat_pc, alpha=0.25).numpy()

    cbf_ch = CBFPrecodedChannel(rg, sm, precision="double", device="cpu")
    arrays["cbf_ch_heff"] = cbf_ch(h_pc, tx_power, h_hat=h_hat_pc).numpy()

    # EyePrecodedChannel: num_tx_ant == num_streams_per_tx
    h_eye = crandn((batch, num_rx, num_rx_ant, num_tx, num_streams_per_tx, num_ofdm, fft_size), gen)
    arrays["eye_h"] = h_eye.numpy()
    eye_ch = EyePrecodedChannel(rg, sm, precision="double", device="cpu")
    arrays["eye_ch_heff"] = eye_ch(h_eye, tx_power).numpy()

    # 2. TDL covariance matrices (NLoS A and LoS D)
    arrays["cov_f_a"] = tdl_freq_cov_mat("A", 30e3, 8, 100e-9, precision="double", device="cpu").numpy()
    arrays["cov_f_d"] = tdl_freq_cov_mat("D", 30e3, 8, 100e-9, precision="double", device="cpu").numpy()
    arrays["cov_t_a"] = tdl_time_cov_mat("A", 10.0, 3.5e9, 35.7e-6, 8, precision="double", device="cpu").numpy()
    arrays["cov_t_d"] = tdl_time_cov_mat("D", 10.0, 3.5e9, 35.7e-6, 8, precision="double", device="cpu").numpy()

    # 3. LMMSEChannelEstimator ("t-f", "f-t", "f-t-s")
    rg_ce = ResourceGrid(
        num_ofdm_symbols=8,
        fft_size=12,
        subcarrier_spacing=30e3,
        num_tx=2,
        num_streams_per_tx=2,
        cyclic_prefix_length=4,
        num_guard_carriers=(1, 2),  # eff_sc = 8
        dc_null=True,
        pilot_pattern="kronecker",
        pilot_ofdm_symbol_indices=[1, 6],
        precision="double",
        device="cpu",
    )
    y_ce = crandn((batch, 2, 4, 8, 12), gen)
    no_ce = torch.tensor([0.08, 0.25], dtype=torch.float64)
    cov_f = torch.from_numpy(arrays["cov_f_a"])
    cov_t = torch.from_numpy(arrays["cov_t_a"])
    # Hermitian PD spatial covariance [4, 4] with unit diagonal
    a_sp = crandn((4, 4), gen)
    cov_s = a_sp @ a_sp.mH + 0.5 * torch.eye(4, dtype=torch.complex128)
    d_sp = cov_s.diagonal().real.sqrt()
    cov_s = cov_s / (d_sp[:, None] * d_sp[None, :])

    arrays["ce_pilot_mask"] = rg_ce.pilot_pattern.mask.numpy()
    arrays["ce_pilots"] = rg_ce.pilot_pattern.pilots.numpy()
    arrays["ce_y"] = y_ce.numpy()
    arrays["ce_no"] = no_ce.numpy()
    arrays["ce_cov_s"] = cov_s.numpy()

    for order in ("t-f", "f-t", "f-t-s"):
        est = LMMSEChannelEstimator(
            rg_ce,
            cov_mat_time=cov_t,
            cov_mat_freq=cov_f,
            cov_mat_space=cov_s if "s" in order else None,
            order=order,
            precision="double",
            device="cpu",
        )
        hh, ev = est(y_ce, no_ce)
        tag = order.replace("-", "_")
        arrays[f"lmmse_{tag}_h"] = hh.numpy()
        arrays[f"lmmse_{tag}_ev"] = ev.numpy()

    OUT.mkdir(parents=True, exist_ok=True)
    out_path = OUT / "precoding_and_lmmse.npz"
    np.savez_compressed(out_path, **VERSION, **arrays)
    print(f"wrote {out_path} ({out_path.stat().st_size / 1024:.1f} KB, {len(arrays)} arrays)")


if __name__ == "__main__":
    main()
