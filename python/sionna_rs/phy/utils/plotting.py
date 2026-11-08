"""Bit and block error rate plots.

Follows `plot_ber` and `PlotBER` in Sionna 2.2.1's
`sionna/phy/utils/plotting.py` (kind py). Needs matplotlib (the `plot`
extra), imported when a plot is drawn.

`PlotBER` keeps the curves of several simulations so they can be drawn
together, and `PlotBER.simulate` runs `sim_ber` and adds its results. Unlike
Sionna it takes no `compile_mode`: compile `mc_fun` with `torch.compile`
before passing it, if wanted.
"""

from collections.abc import Callable
from itertools import compress

import numpy as np
import torch

from sionna_rs.phy.utils.sim_ber import sim_ber

__all__ = ["plot_ber", "PlotBER"]


def _curves(snr_db, ber):
    """Both arguments as lists of curves, one SNR axis per curve."""
    bers = ber if isinstance(ber, list) else [ber]
    if not bers:
        raise ValueError("ber must contain at least one curve.")
    snrs = snr_db if isinstance(snr_db, list) else [snr_db] * len(bers)
    if len(snrs) != len(bers):
        raise ValueError("snr_db has invalid size.")
    if any(len(s) != len(b) for s, b in zip(snrs, bers)):
        raise ValueError("Each SNR curve must match its BER curve length.")
    return snrs, bers


def _per_curve(value, num_curves: int, kind: type, name: str, default):
    """A scalar `value` repeated per curve, or a list of one per curve."""
    if value is None:
        return [default] * num_curves
    if isinstance(value, kind):
        return [value] * num_curves
    if not isinstance(value, list):
        raise TypeError(f"{name} must be {kind.__name__} or list of {kind.__name__}.")
    if len(value) != num_curves:
        raise ValueError(f"{name} has invalid size.")
    if not all(isinstance(v, kind) for v in value):
        raise TypeError(f"{name} must be {kind.__name__} or list of {kind.__name__}.")
    return value


def plot_ber(snr_db, ber, legend="", ylabel: str = "BER", title: str = "Bit Error Rate",
             ebno: bool = True, is_bler=None, xlim=None, ylim=None, save_fig: bool = False,
             path: str = ""):
    """Plot error rate curves on a log scale, BLER curves dashed. Returns
    `(figure, axes)`; with `save_fig`, saves to `path` and closes the figure.

    :param snr_db, ber: one curve, or lists of them.
    :param legend: one label, or one per curve.
    :param ebno: label the x-axis Eb/N0 rather than Es/N0.
    :param is_bler: whether each curve is a BLER.
    """
    import matplotlib.pyplot as plt
    if not isinstance(title, str):
        raise TypeError("title must be str.")
    snrs, bers = _curves(snr_db, ber)
    legend = _per_curve(legend, len(bers), str, "legend", "")
    is_bler = _per_curve(is_bler, len(bers), bool, "is_bler", False)

    fig, ax = plt.subplots(figsize=(16, 10))
    plt.xticks(fontsize=18)
    plt.yticks(fontsize=18)
    if xlim is not None:
        plt.xlim(xlim)
    if ylim is not None:
        plt.ylim(ylim)
    plt.title(title, fontsize=25)
    for snr, rate, bler in zip(snrs, bers, is_bler):
        plt.semilogy(snr, rate, "--" if bler else "", linewidth=2)
    plt.grid(which="both")
    plt.xlabel("$E_b/N_0$ (dB)" if ebno else "$E_s/N_0$ (dB)", fontsize=25)
    plt.ylabel(ylabel, fontsize=25)
    if any(legend):
        plt.legend(legend, fontsize=20)
    if save_fig:
        plt.savefig(path)
        plt.close(fig)
    return fig, ax


class PlotBER:
    """A collection of error rate curves, drawn together on each call.

    :param title: the figure title.
    """

    def __init__(self, title: str = "Bit/Block Error Rate"):
        if not isinstance(title, str):
            raise TypeError("title must be str.")
        self._title = title
        self._bers: list = []
        self._snrs: list = []
        self._legends: list[str] = []
        self._is_bler: list[bool] = []

    def __call__(self, snr_db=None, ber=None, legend=None, is_bler=None, show_ber: bool = True,
                 show_bler: bool = True, xlim=None, ylim=None, save_fig: bool = False,
                 path: str = "") -> None:
        """Draw the stored curves and, for this plot only, the curves given.

        :param show_ber, show_bler: include the BER, respectively BLER, curves.
        """
        if not isinstance(path, str):
            raise TypeError("path must be str.")
        if not isinstance(save_fig, bool):
            raise TypeError("save_fig must be bool.")
        snr_db = [] if snr_db is None else snr_db
        ber = [] if ber is None else ber
        legend = [] if legend is None else legend
        is_bler = [] if is_bler is None else is_bler
        if isinstance(ber, list) and not isinstance(snr_db, list):
            snr_db = [snr_db] * len(ber)
        as_list = lambda x: x if isinstance(x, list) else [x]  # noqa: E731
        snrs = self._snrs + as_list(snr_db)
        bers = self._bers + as_list(ber)
        legends = self._legends + as_list(legend)
        blers = self._is_bler + as_list(is_bler)
        legends += [""] * (len(bers) - len(legends))
        blers += [False] * (len(bers) - len(blers))

        keep = [(bler and show_bler) or (not bler and show_ber) for bler in blers]
        snrs, bers, legends, blers = (list(compress(x, keep))
                                      for x in (snrs, bers, legends, blers))
        ylabel = "BER / BLER"
        if blers and all(blers):
            ylabel = "BLER"
        elif blers and not any(blers):
            ylabel = "BER"
        if bers:
            plot_ber(snr_db=snrs, ber=bers, legend=legends, is_bler=blers, title=self._title,
                     ylabel=ylabel, xlim=xlim, ylim=ylim, save_fig=save_fig, path=path)

    @property
    def title(self) -> str:
        return self._title

    @title.setter
    def title(self, title: str) -> None:
        if not isinstance(title, str):
            raise TypeError("title must be string.")
        self._title = title

    @property
    def ber(self) -> list:
        return self._bers

    @property
    def snr(self) -> list:
        return self._snrs

    @property
    def legend(self) -> list[str]:
        return self._legends

    @property
    def is_bler(self) -> list[bool]:
        return self._is_bler

    def simulate(self, mc_fun: Callable, ebno_dbs, batch_size: int, max_mc_iter: int,
                 legend: str = "", add_ber: bool = True, add_bler: bool = False,
                 soft_estimates: bool = False, num_target_bit_errors: int | None = None,
                 num_target_block_errors: int | None = None, target_ber: float | None = None,
                 target_bler: float | None = None, early_stop: bool = True,
                 add_results: bool = True, forward_keyboard_interrupt: bool = True,
                 show_fig: bool = True, verbose: bool = True):
        """Run `sim_ber`, store its BER (and BLER) curves, and draw them.
        With `add_results=False` they are drawn but not kept. Returns
        `(ber, bler)`."""
        ber, bler = sim_ber(mc_fun, ebno_dbs, batch_size, max_mc_iter,
                            soft_estimates=soft_estimates,
                            num_target_bit_errors=num_target_bit_errors,
                            num_target_block_errors=num_target_block_errors,
                            target_ber=target_ber, target_bler=target_bler,
                            early_stop=early_stop, verbose=verbose,
                            forward_keyboard_interrupt=forward_keyboard_interrupt)
        ebno = (ebno_dbs.cpu().numpy() if isinstance(ebno_dbs, torch.Tensor)
                else np.asarray(ebno_dbs))
        if add_ber:
            self.add(ebno, ber.cpu().numpy(), legend=legend)
        if add_bler:
            self.add(ebno, bler.cpu().numpy(), is_bler=True, legend=legend + " (BLER)")
        if show_fig:
            self()
        if not add_results:
            for _ in range(int(add_ber) + int(add_bler)):
                self.remove(-1)
        return ber, bler

    def add(self, ebno_db, ber, is_bler: bool = False, legend: str = "") -> None:
        """Store a curve."""
        if len(ebno_db) != len(ber):
            raise ValueError("ebno_db and ber must have same number of elements.")
        if not isinstance(legend, str):
            raise TypeError("legend must be str.")
        if not isinstance(is_bler, bool):
            raise TypeError("is_bler must be bool.")
        self._bers.append(ber)
        self._snrs.append(ebno_db)
        self._legends.append(legend)
        self._is_bler.append(is_bler)

    def reset(self) -> None:
        """Forget every stored curve."""
        self._bers, self._snrs, self._legends, self._is_bler = [], [], [], []

    def remove(self, idx: int = -1) -> None:
        """Forget the curve at `idx`."""
        if not isinstance(idx, int):
            raise TypeError("idx must be int.")
        for store in (self._bers, self._snrs, self._legends, self._is_bler):
            del store[idx]
