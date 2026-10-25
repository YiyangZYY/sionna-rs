"""Test vectors for `phy/fec/scrambling`, `phy/fec/interleaving`, and `phy/fec/utils`,
from Sionna 2.2.1.

Writes `fixtures/phy/fec/scrambling_interleaving_utils.npz` in double precision on CPU.

    python tools/fixtures/phy/fec/scrambling_interleaving_utils.py
"""

from pathlib import Path

import numpy as np
import sionna
import torch
from sionna.phy.fec.interleaving import (
    Deinterleaver,
    RandomInterleaver,
    RowColumnInterleaver,
    Turbo3GPPInterleaver,
)
from sionna.phy.fec.scrambling import Descrambler, Scrambler, TB5GScrambler
from sionna.phy.fec.utils import bin2int, int2bin, int_mod_2, j_fun, j_fun_inv, llr2mi
from sionna.phy.nr.utils import generate_prng_seq

OUT = Path(__file__).parents[4] / "fixtures" / "phy" / "fec"
VERSION = {"sionna_version": np.str_(sionna.__version__)}


def main():
    gen = torch.Generator().manual_seed(401)
    arrays = {}

    # 1. 38.211 Gold sequence
    arrays["prng_0"] = generate_prng_seq(256, 0)
    arrays["prng_pusch"] = generate_prng_seq(256, 1234 * 2**15 + 513)
    arrays["prng_max"] = generate_prng_seq(256, 2**31 - 1)

    # 2. Scrambler, TB5GScrambler, Descrambler
    bits = torch.randint(0, 2, (3, 2, 128), generator=gen, dtype=torch.int32).to(torch.float64)
    llrs = torch.randn((3, 2, 128), generator=gen, dtype=torch.float64) * 3.0
    explicit_seq = torch.randint(0, 2, (1, 1, 128), generator=gen, dtype=torch.int32).to(torch.float64)

    arrays["bits"] = bits.numpy()
    arrays["llrs"] = llrs.numpy()
    arrays["explicit_seq"] = explicit_seq.numpy()

    scr_exp = Scrambler(sequence=explicit_seq, binary=True, precision="double", device="cpu")
    arrays["scr_exp_bits"] = scr_exp(bits).numpy()
    arrays["scr_exp_llrs"] = scr_exp(llrs, binary=False).numpy()

    scr_pusch = TB5GScrambler(n_rnti=4321, n_id=512, binary=True, channel_type="PUSCH",
                              precision="double", device="cpu")
    arrays["tb_pusch_bits"] = scr_pusch(bits).numpy()
    arrays["tb_pusch_llrs"] = Descrambler(scr_pusch, binary=False)(llrs).numpy()

    scr_pdsch = TB5GScrambler(n_rnti=4321, n_id=512, binary=True, channel_type="PDSCH",
                              codeword_index=1, precision="double", device="cpu")
    arrays["tb_pdsch_cw1"] = scr_pdsch(bits).numpy()

    scr_ms = TB5GScrambler(n_rnti=[100, 200], n_id=[10, 20], binary=True, channel_type="PUSCH",
                           precision="double", device="cpu")
    arrays["tb_ms_bits"] = scr_ms(bits).numpy()
    arrays["tb_ms_llrs"] = Descrambler(scr_ms, binary=False)(llrs).numpy()

    # 3. Interleavers & Deinterleaver
    x_rc = torch.arange(3 * 23, dtype=torch.float64).reshape(3, 23)
    arrays["x_rc"] = x_rc.numpy()
    rc = RowColumnInterleaver(row_depth=5, axis=-1, precision="double", device="cpu")
    arrays["rc_out"] = rc(x_rc).numpy()
    arrays["rc_inv"] = Deinterleaver(rc)(torch.from_numpy(arrays["rc_out"])).numpy()

    x_3d = torch.arange(2 * 5 * 11, dtype=torch.float64).reshape(2, 5, 11)
    arrays["x_3d"] = x_3d.numpy()
    ri_const = RandomInterleaver(seed=77, keep_batch_constant=True, axis=-1, precision="double", device="cpu")
    arrays["ri_const_out"] = ri_const(x_3d).numpy()
    ri_var = RandomInterleaver(seed=77, keep_batch_constant=False, axis=1, precision="double", device="cpu")
    arrays["ri_var_out"] = ri_var(x_3d).numpy()
    arrays["ri_s_min"] = np.int64(ri_const.find_s_min(seed=77, seq_length=32))

    x_t40 = torch.arange(2 * 40, dtype=torch.float64).reshape(2, 40)
    x_t75 = torch.arange(2 * 75, dtype=torch.float64).reshape(2, 75)
    arrays["x_t40"] = x_t40.numpy()
    arrays["x_t75"] = x_t75.numpy()
    ti = Turbo3GPPInterleaver(axis=-1, precision="double", device="cpu")
    arrays["ti_40_out"] = ti(x_t40).numpy()
    arrays["ti_75_out"] = ti(x_t75).numpy()

    # 4. fec/utils
    mu = torch.tensor([1e-12, 0.05, 0.5, 2.0, 10.0, 50.0], dtype=torch.float64)
    mi = torch.tensor([1e-12, 0.1, 0.5, 0.9, 0.999, 1.0], dtype=torch.float64)
    llr_u = torch.randn((4, 32), generator=gen, dtype=torch.float64) * 2.5
    s_u = torch.where(torch.randint(0, 2, (4, 32), generator=gen) == 1, 1.0, -1.0).to(torch.float64)
    bin_t = torch.randint(0, 2, (5, 6), generator=gen, dtype=torch.int32)
    int_t = torch.tensor([0, 5, 12, 63], dtype=torch.int32)
    mod_f = torch.tensor([-2.6, -1.1, 0.0, 1.4, 2.7, 3.9], dtype=torch.float64)

    arrays["mu"] = mu.numpy()
    arrays["j_mu"] = j_fun(mu).numpy()
    arrays["mi"] = mi.numpy()
    arrays["j_inv_mi"] = j_fun_inv(mi).numpy()
    arrays["llr_u"] = llr_u.numpy()
    arrays["s_u"] = s_u.numpy()
    arrays["llr2mi_all"] = llr2mi(llr_u, s_u, reduce_dims=True).numpy()
    arrays["llr2mi_last"] = llr2mi(llr_u, s_u, reduce_dims=False).numpy()
    arrays["bin_t"] = bin_t.numpy()
    arrays["bin2int_t"] = bin2int(bin_t).numpy()
    arrays["int_t"] = int_t.numpy()
    arrays["int2bin_t"] = int2bin(int_t, 6).numpy()
    arrays["mod_f"] = mod_f.numpy()
    arrays["mod_f_out"] = int_mod_2(mod_f).numpy()

    OUT.mkdir(parents=True, exist_ok=True)
    out_path = OUT / "scrambling_interleaving_utils.npz"
    np.savez_compressed(out_path, **VERSION, **arrays)
    print(f"wrote {out_path} ({out_path.stat().st_size / 1024:.1f} KB, {len(arrays)} arrays)")


if __name__ == "__main__":
    main()
