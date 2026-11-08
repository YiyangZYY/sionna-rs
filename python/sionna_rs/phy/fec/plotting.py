"""EXIT charts of LDPC codes: the analytic curves and decoding trajectories.

Follows `sionna/phy/fec/plotting.py` in Sionna 2.2.1 (kind py). Plotting
needs matplotlib (the `plot` extra), imported when a plot is drawn;
`get_exit_analytic` needs only NumPy.

`get_exit_analytic` gives the EXIT curves of the variable and check nodes of
a code's degree distribution on an AWGN channel, with the Gaussian
approximation and the J-function of Brannstrom et al. (2005): for edge-
perspective degree fractions `lambda_i` (variable) and `rho_i` (check),

```text
    I_E,V(I_A) = sum_i lambda_i J(mu_ch + (i - 1) J^-1(I_A))
    I_E,C(I_A) = 1 - sum_i rho_i J((i - 1) J^-1(1 - I_A))
```

with channel LLR mean `mu_ch = sigma^2 / 2`, `sigma^2 = 4 / N0`.
"""

import numpy as np
import torch

from sionna_rs.phy.fec.utils import j_fun, j_fun_inv

__all__ = ["plot_trajectory", "plot_exit_chart", "get_exit_analytic"]


def plot_trajectory(plot, mi_v: np.ndarray, mi_c: np.ndarray, ebno: float | None = None) -> None:
    """Draw a decoding trajectory on an EXIT chart (`plot`, as returned by
    `plot_exit_chart`) from the variable and check node mutual information per
    iteration, e.g. two `EXITCallback`s."""
    if len(mi_v) != len(mi_c):
        raise ValueError("mi_v and mi_c must have same length.")
    iters = np.shape(mi_v)[0] - 1
    x = np.zeros([2 * iters])
    y = np.zeros([2 * iters])
    y[1] = mi_v[0]  # the staircase: up to the VN curve, across to the CN curve
    for i in range(1, iters):
        x[2 * i] = mi_c[i - 1]
        y[2 * i] = mi_v[i - 1]
        x[2 * i + 1] = mi_c[i - 1]
        y[2 * i + 1] = mi_v[i]
    label = "Actual trajectory" + (f" @ {ebno} dB" if ebno is not None else "")
    plot.plot(x, y, "-", linewidth=3, color="g", label=label)
    plot.legend(fontsize=18)


def plot_exit_chart(mi_a: np.ndarray | None = None, mi_ev: np.ndarray | None = None,
                    mi_ec: np.ndarray | None = None, title: str = "EXIT-Chart"):
    """An EXIT chart with the variable node curve `mi_ev(mi_a)` and the check
    node curve, mirrored, `mi_a(mi_ec)`. Returns `matplotlib.pyplot`."""
    import matplotlib.pyplot as plt
    if not isinstance(title, str):
        raise TypeError("title must be a string.")
    if (mi_ev is not None or mi_ec is not None) and mi_a is None:
        raise ValueError("mi_a cannot be None if mi_e is provided.")
    if mi_ev is not None and len(mi_a) != len(mi_ev):
        raise ValueError("mi_a and mi_ev must have same length.")
    if mi_ec is not None and len(mi_a) != len(mi_ec):
        raise ValueError("mi_a and mi_ec must have same length.")
    plt.figure(figsize=(10, 10))
    plt.title(title, fontsize=25)
    plt.xlabel("$I_{a}^v$, $I_{e}^c$", fontsize=25)
    plt.ylabel("$I_{e}^v$, $I_{a}^c$", fontsize=25)
    plt.grid(visible=True, which="major")
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.xticks(fontsize=18)
    plt.yticks(fontsize=18)
    if mi_ec is not None:
        plt.plot(mi_ec, mi_a, "r", linewidth=3, label="Check node")
        plt.legend()
    if mi_ev is not None:
        plt.plot(mi_a, mi_ev, "b", linewidth=3, label="Variable node")
        plt.legend()
    return plt


def get_exit_analytic(pcm: np.ndarray, ebno_db: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`(mi_a, mi_ev, mi_ec)`: the a priori information grid and the variable
    and check node EXIT curves of the code `pcm` at `ebno_db`."""
    n = pcm.shape[1]
    k = n - pcm.shape[0]
    snr = 10 ** (ebno_db / 10) * k / n
    noise_var = 1 / (2 * snr)
    sigma_llr = np.sqrt(4 / noise_var)
    mu_llr = sigma_llr**2 / 2

    # Degree histograms, then the edge-perspective fractions.
    c_max = int(np.max(np.sum(pcm, axis=1)) + 1)
    v_max = int(np.max(np.sum(pcm, axis=0)) + 1)
    c = np.histogram(np.sum(pcm, axis=1), bins=c_max, range=(0, c_max), density=False)[0]
    v = np.histogram(np.sum(pcm, axis=0), bins=v_max, range=(0, v_max), density=False)[0]
    rho = np.array([(i - 1) * c[i] if i else 0.0 for i in range(c_max)], dtype=np.float64)
    rho /= rho.sum()
    lam = np.array([(i - 1) * v[i] if i else 0.0 for i in range(v_max)], dtype=np.float64)
    lam /= lam.sum()

    mi_a = np.arange(0.002, 0.998, 0.001)
    mi_ec = np.zeros_like(mi_a)
    for i in range(1, c_max):
        mi_ec += rho[i] * j_fun((i - 1.0) * j_fun_inv(torch.from_numpy(1 - mi_a))).numpy()
    mi_ec = 1 - mi_ec
    mi_ev = np.zeros_like(mi_a)
    for i in range(1, v_max):
        mi_ev += lam[i] * j_fun(mu_llr + (i - 1.0) * j_fun_inv(torch.from_numpy(mi_a))).numpy()
    return mi_a, mi_ev, mi_ec
