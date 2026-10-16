"""Test vectors for `phy/ofdm` basics and `phy/mimo/stream_management`, from Sionna 2.2.1.

Writes `fixtures/phy/ofdm/basics.npz` in double precision on CPU:
- `StreamManagement` properties for a 2-RX × 4-TX multi-stream layout;
- `ResourceGrid`, `PilotPattern` (normalized), `ResourceGridMapper`,
  `ResourceGridDemapper` (5D and 6D) and `RemoveNulledSubcarriers`;
- `OFDMModulator` and `OFDMDemodulator` (scalar CP, variable per-symbol CP,
  and negative `l_min` phase compensation with trailing samples).

    python tools/fixtures/phy/ofdm.py
"""

from pathlib import Path

import numpy as np
import sionna
import torch
from sionna.phy.mimo import StreamManagement
from sionna.phy.ofdm import (
    OFDMDemodulator,
    OFDMModulator,
    PilotPattern,
    RemoveNulledSubcarriers,
    ResourceGrid,
    ResourceGridDemapper,
    ResourceGridMapper,
)

OUT = Path(__file__).parents[3] / "fixtures" / "phy" / "ofdm"
VERSION = {"sionna_version": np.str_(sionna.__version__)}


def crandn(shape, gen):
    r = torch.randn(shape, generator=gen, dtype=torch.float64)
    i = torch.randn(shape, generator=gen, dtype=torch.float64)
    return torch.complex(r, i)


def main():
    gen = torch.Generator().manual_seed(101)
    arrays = {}

    # 1. StreamManagement (2 RX, 4 TX, 2 streams/TX -> 4 streams/RX)
    assoc = np.array([[1, 0, 1, 0], [0, 1, 0, 1]], dtype=np.int32)
    sm = StreamManagement(assoc, num_streams_per_tx=2)
    arrays["sm_assoc"] = assoc
    arrays["sm_precoding_ind"] = sm.precoding_ind
    arrays["sm_stream_assoc"] = sm.stream_association
    arrays["sm_det_des"] = sm.detection_desired_ind
    arrays["sm_det_undes"] = sm.detection_undesired_ind
    arrays["sm_tx_stream_ids"] = sm.tx_stream_ids
    arrays["sm_rx_stream_ids"] = sm.rx_stream_ids
    arrays["sm_stream_ind"] = sm.stream_ind

    # 2. ResourceGrid + custom normalized PilotPattern + Mapper/Demapper/Remover
    num_tx, num_streams, num_ofdm, fft_size = 4, 2, 6, 32
    gc = (3, 4)
    eff_sc = fft_size - 1 - sum(gc)  # dc_null=True -> 24
    mask = np.zeros((num_tx, num_streams, num_ofdm, eff_sc), dtype=np.int32)
    mask[:, :, [1, 4], ::2] = 1
    num_pilots = int(mask[0, 0].sum())
    pilots_raw = crandn((num_tx, num_streams, num_pilots), gen) * 2.5
    pp = PilotPattern(mask, pilots_raw, normalize=True, precision="double", device="cpu")
    rg = ResourceGrid(
        num_ofdm_symbols=num_ofdm, fft_size=fft_size, subcarrier_spacing=30e3,
        num_tx=num_tx, num_streams_per_tx=num_streams, cyclic_prefix_length=6,
        num_guard_carriers=gc, dc_null=True, pilot_pattern=pp,
        precision="double", device="cpu",
    )
    mapper = ResourceGridMapper(rg, precision="double", device="cpu")
    demapper = ResourceGridDemapper(rg, sm, precision="double", device="cpu")
    remover = RemoveNulledSubcarriers(rg, precision="double", device="cpu")

    x_data = crandn((3, num_tx, num_streams, rg.num_data_symbols), gen)
    rg_mapped = mapper(x_data)
    # Build a 5D RX-ordered grid and a 6D LLR-like grid to exercise stream reordering.
    y_rx_5d = crandn((3, sm.num_rx, sm.num_streams_per_rx, num_ofdm, fft_size), gen)
    y_rx_6d = torch.randn((3, sm.num_rx, sm.num_streams_per_rx, num_ofdm, fft_size, 4),
                          generator=gen, dtype=torch.float64)

    arrays["rg_mask"] = mask
    arrays["rg_pilots_raw"] = pilots_raw.numpy()
    arrays["rg_pilots_norm"] = pp.pilots.numpy()
    arrays["rg_type"] = rg.build_type_grid().numpy()
    arrays["rg_eff_sc"] = rg.effective_subcarrier_ind
    arrays["rg_x_data"] = x_data.numpy()
    arrays["rg_mapped"] = rg_mapped.numpy()
    arrays["rg_removed"] = remover(rg_mapped).numpy()
    arrays["rg_y_rx_5d"] = y_rx_5d.numpy()
    arrays["rg_demapped_5d"] = demapper(y_rx_5d).numpy()
    arrays["rg_y_rx_6d"] = y_rx_6d.numpy()
    arrays["rg_demapped_6d"] = demapper(y_rx_6d).numpy()

    # 3. OFDMModulator & OFDMDemodulator (scalar CP, variable CP, negative l_min + tail)
    x_mod = crandn((2, 1, 2, 4, 32), gen)
    mod_scalar = OFDMModulator(cyclic_prefix_length=8, precision="double", device="cpu")
    demod_scalar = OFDMDemodulator(fft_size=32, l_min=-6, cyclic_prefix_length=8,
                                   precision="double", device="cpu")
    y_time_scalar = mod_scalar(x_mod)
    tail = crandn((2, 1, 2, 5), gen)
    y_time_tail = torch.cat([y_time_scalar, tail], dim=-1)
    x_demod_scalar = demod_scalar(y_time_tail)

    cp_var = np.array([10, 6, 6, 8], dtype=np.int32)
    mod_var = OFDMModulator(cyclic_prefix_length=cp_var, precision="double", device="cpu")
    demod_var = OFDMDemodulator(fft_size=32, l_min=-4, cyclic_prefix_length=cp_var,
                                precision="double", device="cpu")
    y_time_var = mod_var(x_mod)
    x_demod_var = demod_var(y_time_var)

    arrays["mod_x"] = x_mod.numpy()
    arrays["mod_y_scalar"] = y_time_scalar.numpy()
    arrays["demod_y_tail"] = y_time_tail.numpy()
    arrays["demod_x_scalar"] = x_demod_scalar.numpy()
    arrays["mod_cp_var"] = cp_var
    arrays["mod_y_var"] = y_time_var.numpy()
    arrays["demod_x_var"] = x_demod_var.numpy()

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "basics.npz"
    np.savez_compressed(path, **VERSION, **arrays)
    print(f"wrote {path}: {len(arrays)} arrays")


if __name__ == "__main__":
    main()
