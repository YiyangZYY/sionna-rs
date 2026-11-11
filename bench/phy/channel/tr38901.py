"""3GPP TR 38.901 channel generation (CDL and UMa): Sionna 2.2.1 vs sionna-rs on GPU.

    python bench/phy/channel/tr38901.py
"""

import time

import torch
from sionna.phy.channel.tr38901 import CDL as SionnaCDL
from sionna.phy.channel.tr38901 import PanelArray as SionnaPanelArray
from sionna.phy.channel.tr38901 import UMa as SionnaUMa

from sionna_rs.phy.channel.topology import gen_single_sector_topology
from sionna_rs.phy.channel.tr38901 import CDL, PanelArray, UMa

BATCHES = [8, 64, 128]


def time_ms(fn, reps=15):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / reps * 1e3


if not torch.cuda.is_available():
    raise SystemExit("CUDA GPU required")

print(f"GPU: {torch.cuda.get_device_name(0)}, torch {torch.__version__}\n")
print(f"{'model':<16}{'batch':>6}{'Sionna ms':>11}{'ours ms':>10}{'vs Sionna':>11}")

kw_ut = dict(num_rows_per_panel=1, num_cols_per_panel=2, polarization="dual",
             polarization_type="cross", antenna_pattern="omni", carrier_frequency=3.5e9)
kw_bs = dict(num_rows_per_panel=2, num_cols_per_panel=4, polarization="dual",
             polarization_type="cross", antenna_pattern="38.901", carrier_frequency=3.5e9)

for batch in BATCHES:
    ut_s, bs_s = SionnaPanelArray(**kw_ut, device="cuda:0"), SionnaPanelArray(**kw_bs, device="cuda:0")
    s_cdl = SionnaCDL("A", 100e-9, 3.5e9, ut_s, bs_s, "downlink", device="cuda:0")
    ut_r, bs_r = PanelArray(**kw_ut, device="cuda"), PanelArray(**kw_bs, device="cuda")
    r_cdl = CDL("A", 100e-9, 3.5e9, ut_r, bs_r, "downlink", device="cuda")
    t_s = time_ms(lambda: s_cdl(batch, 14, 15e3 * 64))
    t_r = time_ms(lambda: r_cdl(batch, 14, 15e3 * 64))
    print(f"{'CDL-A(4x16)':<16}{batch:>6}{t_s:>11.2f}{t_r:>10.2f}{t_s / t_r:>10.2f}x")

for batch in BATCHES:
    ut_s, bs_s = SionnaPanelArray(**kw_ut, device="cuda:0"), SionnaPanelArray(**kw_bs, device="cuda:0")
    s_uma = SionnaUMa(3.5e9, "low", ut_s, bs_s, "downlink", device="cuda:0")
    ut_r, bs_r = PanelArray(**kw_ut, device="cuda"), PanelArray(**kw_bs, device="cuda")
    r_uma = UMa(3.5e9, "low", ut_r, bs_r, "downlink", device="cuda")
    topo = gen_single_sector_topology(batch, 4, "uma", device="cuda")
    s_uma.set_topology(*topo)
    r_uma.set_topology(*topo)
    t_s = time_ms(lambda: s_uma(14, 15e3 * 64))
    t_r = time_ms(lambda: r_uma(batch, 14, 15e3 * 64))
    print(f"{'UMa(4UT,4x16)':<16}{batch:>6}{t_s:>11.2f}{t_r:>10.2f}{t_s / t_r:>10.2f}x")
