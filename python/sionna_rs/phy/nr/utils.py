"""5G NR helper functions.

Follows `generate_prng_seq` in Sionna 2.2.1's `sionna/phy/nr/utils.py`
(kind py). The MCS tables and the other helpers of that file come with PUSCH.
"""

import numpy as np

__all__ = ["generate_prng_seq"]


def generate_prng_seq(length: int, c_init: int) -> np.ndarray:
    """The pseudo-random sequence `c(n)` of 3GPP TS 38.211, Section 5.2.1.

    A length-31 Gold sequence: two LFSRs `x1` (fixed start `1, 0, ..., 0`) and
    `x2` (start `c_init` in binary, least significant bit first), each run for
    `N_c = 1600` steps before the output `c(n) = x1(n + N_c) + x2(n + N_c) mod 2`.

    :param length: number of output bits, at least 1.
    :param c_init: initial state of `x2`, in `[0, 2^31 - 1]`.
    :return: `[length]` float64 array of zeros and ones.
    """
    if int(length) != length or length <= 0:
        raise ValueError(f"length must be a positive integer, got {length}")
    if int(c_init) != c_init or not 0 <= c_init < 2**31:
        raise ValueError(f"c_init must be an integer in [0, 2^31 - 1], got {c_init}")
    length, c_init = int(length), int(c_init)
    n_c = 1600
    total = length + n_c + 31
    x1 = [0] * total
    x2 = [0] * total
    x1[0] = 1
    for i in range(31):
        x2[i] = (c_init >> i) & 1
    for n in range(length + n_c):
        x1[n + 31] = (x1[n + 3] + x1[n]) % 2
        x2[n + 31] = (x2[n + 3] + x2[n + 2] + x2[n + 1] + x2[n]) % 2
    return np.array([(x1[n + n_c] + x2[n + n_c]) % 2 for n in range(length)], dtype=np.float64)
