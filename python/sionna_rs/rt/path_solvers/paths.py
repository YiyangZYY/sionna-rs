"""Ray-traced propagation paths and CIR / CFR / tap conversion.

Follows `Paths` in Sionna RT 2.2.1's `sionna/rt/path_solvers/paths.py`.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor

from sionna_rs.rt.constants import PI


class Paths:
    """Propagation paths between transmitters and receivers.

    Attributes
    ----------
    a : tuple[Tensor, Tensor]
        `(a_real, a_imag)` complex path coefficients, each of shape
        `[num_rx, num_rx_ant, num_tx, num_tx_ant, num_paths]`.
    tau : Tensor
        Propagation delays [s] of shape `[num_rx, num_tx, num_paths]`
        (synthetic array) or `[num_rx, num_rx_ant, num_tx, num_tx_ant, num_paths]`.
    theta_t, phi_t, theta_r, phi_r : Tensor
        Departure / arrival zenith and azimuth angles [rad], shape `[num_rx, num_tx, num_paths]`.
    interactions : Tensor
        Interaction type codes `[num_rx, num_tx, max_depth, num_paths]` (int32).
    vertices : Tensor
        Interaction coordinates `[num_rx, num_tx, max_depth, num_paths, 3]` [m].
    objects : Tensor
        Interacted object IDs `[num_rx, num_tx, max_depth, num_paths]` (`-1` unused).
    valid : Tensor
        Boolean mask `[num_rx, num_tx, num_paths]`.
    doppler : Tensor
        Doppler frequency shifts [Hz], shape `[num_rx, num_tx, num_paths]`.
    """

    def __init__(
        self,
        a: tuple[Tensor, Tensor],
        tau: Tensor,
        theta_t: Tensor,
        phi_t: Tensor,
        theta_r: Tensor,
        phi_r: Tensor,
        interactions: Tensor,
        vertices: Tensor,
        objects: Tensor,
        valid: Tensor,
        doppler: Tensor,
        synthetic_array: bool = True,
        *,
        propagation_phase: Tensor | None = None,
    ) -> None:
        self.a = a
        self.tau = tau
        self.theta_t = theta_t
        self.phi_t = phi_t
        self.theta_r = theta_r
        self.phi_r = phi_r
        self.interactions = interactions
        self.vertices = vertices
        self.objects = objects
        self.valid = valid
        self.doppler = doppler
        self.synthetic_array = synthetic_array
        # Solvers include -k0 * distance in a, in the order of valid paths.
        # Keep the original phases to avoid reconstructing large angles from
        # rounded delays. Manually constructed Paths may omit this information.
        self._propagation_phase = propagation_phase

    @property
    def a_complex(self) -> Tensor:
        """Complex path coefficients `[num_rx, num_rx_ant, num_tx, num_tx_ant, num_paths]`."""
        return torch.complex(self.a[0], self.a[1])

    @property
    def num_rx(self) -> int:
        return self.a[0].shape[0]

    @property
    def num_rx_ant(self) -> int:
        return self.a[0].shape[1]

    @property
    def num_tx(self) -> int:
        return self.a[0].shape[2]

    @property
    def num_tx_ant(self) -> int:
        return self.a[0].shape[3]

    @property
    def num_paths(self) -> int:
        return self.a[0].shape[4]

    def _by_receiver(self):
        """Yield views of each receiver, including its packed phase references."""
        if self.num_rx == 1:
            yield self
            return
        # Phase is packed in valid.nonzero() order. Split once for the group
        # so selecting a link never takes a phase from a different receiver.
        phases = [None] * self.num_rx
        if self._propagation_phase is not None:
            counts = self.valid.sum(dim=(1, 2)).tolist()
            phases = self._propagation_phase.split(counts)
        for i, phase in enumerate(phases):
            row = slice(i, i + 1)
            yield Paths(
                a=(self.a[0][row], self.a[1][row]), tau=self.tau[row],
                theta_t=self.theta_t[row], phi_t=self.phi_t[row],
                theta_r=self.theta_r[row], phi_r=self.phi_r[row],
                interactions=self.interactions[row], vertices=self.vertices[row],
                objects=self.objects[row], valid=self.valid[row], doppler=self.doppler[row],
                synthetic_array=self.synthetic_array, propagation_phase=phase,
            )

    def _normalized_tau(self, normalize_delays: bool) -> Tensor:
        tau = self.tau
        if not normalize_delays or self.num_paths == 0:
            return tau
        # Minimum delay across valid paths per (rx, tx) pair
        valid = self.valid
        while valid.ndim < tau.ndim:
            valid = valid.unsqueeze(1)
        inf = torch.tensor(float("inf"), dtype=tau.dtype, device=tau.device)
        tau_masked = torch.where(valid, tau, inf)
        min_tau = tau_masked.amin(dim=-1, keepdim=True)
        min_tau = torch.where(torch.isfinite(min_tau), min_tau, torch.zeros_like(min_tau))
        return torch.where(valid, tau - min_tau, torch.zeros_like(tau))

    def cir(
        self,
        sampling_frequency: float = 1.0,
        num_time_steps: int = 1,
        normalize_delays: bool = True,
        out_type: str = "torch",
    ) -> tuple[Tensor | np.ndarray, Tensor | np.ndarray]:
        """Channel impulse response `(a, tau)`.

        `a` has shape `[num_rx, num_rx_ant, num_tx, num_tx_ant, num_paths, num_time_steps]`
        complex; `tau` has shape `[num_rx, num_tx, num_paths]` (or non-synthetic).
        For solver outputs, delay normalization references both delays and
        carrier phase to the first arrival for each receiver-transmitter pair.
        """
        a_c = self.a_complex  # [R, Ra, T, Ta, P]
        tau = self._normalized_tau(normalize_delays)
        if normalize_delays and self.num_paths and self._propagation_phase is not None:
            # The first arrival has the largest (least negative) unwrapped
            # propagation phase. Remove it from every path, preserving array
            # offsets and relative phases, including those due to materials.
            phases = torch.full_like(self.tau, -torch.inf)
            phases.masked_scatter_(self.valid, self._propagation_phase)
            first = phases.amax(dim=-1, keepdim=True)
            first = torch.where(torch.isfinite(first), first, 0.0)
            rotation = torch.complex(torch.cos(first), -torch.sin(first))
            a_c = a_c * rotation[:, None, :, None, :]

        t_steps = torch.arange(num_time_steps, dtype=tau.dtype, device=tau.device) / float(
            sampling_frequency
        )  # [S]
        # Doppler phase: exp(j * 2 * pi * f_d * t)
        doppler = self.doppler.unsqueeze(1).unsqueeze(3).unsqueeze(-1)  # [R, 1, T, 1, P, 1]
        phase = 2.0 * PI * doppler * t_steps.view(1, 1, 1, 1, 1, num_time_steps)
        a_t = a_c.unsqueeze(-1) * torch.complex(torch.cos(phase), torch.sin(phase))

        if out_type == "numpy":
            return a_t.detach().cpu().numpy(), tau.detach().cpu().numpy()
        return a_t, tau

    def cfr(
        self,
        frequencies: Tensor | np.ndarray,
        sampling_frequency: float = 1.0,
        num_time_steps: int = 1,
        normalize_delays: bool = True,
        normalize: bool = False,
        out_type: str = "torch",
    ) -> Tensor | np.ndarray:
        """Channel frequency response `[num_rx, num_rx_ant, num_tx, num_tx_ant, num_time_steps, num_subcarriers]`.

        Normalization sets the mean power of each nonzero link to one,
        averaging over its antenna pairs, time steps and subcarriers.
        """
        a_t, tau = self.cir(
            sampling_frequency=sampling_frequency,
            num_time_steps=num_time_steps,
            normalize_delays=normalize_delays,
            out_type="torch",
        )
        assert isinstance(a_t, Tensor) and isinstance(tau, Tensor)
        freqs = (
            frequencies.to(dtype=tau.dtype, device=tau.device)
            if isinstance(frequencies, Tensor)
            else torch.as_tensor(frequencies, dtype=tau.dtype, device=tau.device)
        )
        if tau.ndim == 3:
            tau_exp = tau.unsqueeze(1).unsqueeze(3)  # [R, 1, T, 1, P]
        else:
            tau_exp = tau
        # [R, Ra, T, Ta, P, F]
        arg = -2.0 * PI * tau_exp.unsqueeze(-1) * freqs.view(1, 1, 1, 1, 1, -1)
        exp_f = torch.complex(torch.cos(arg), torch.sin(arg))
        # Contract path axis P: a_t [R, Ra, T, Ta, P, S], exp_f [R, 1/Ra, T, 1/Ta, P, F] -> [R, Ra, T, Ta, S, F]
        h = torch.einsum("...ps,...pf->...sf", a_t, exp_f)
        if normalize:
            energy = h.abs().square().mean(dim=(1, 3, 4, 5), keepdim=True)
            h = h / energy.masked_fill(energy == 0, 1).sqrt()
        if out_type == "numpy":
            return h.detach().cpu().numpy()
        return h

    def taps(
        self,
        bandwidth: float,
        l_min: int,
        l_max: int,
        sampling_frequency: float = 1.0,
        num_time_steps: int = 1,
        normalize_delays: bool = True,
        normalize: bool = False,
        out_type: str = "torch",
    ) -> Tensor | np.ndarray:
        """Baseband equivalent channel taps `[num_rx, num_rx_ant, num_tx, num_tx_ant, num_time_steps, L]`.

        Normalization sets the total tap energy of each nonzero link to
        one on average over antenna pairs and time steps.
        """
        a_t, tau = self.cir(
            sampling_frequency=sampling_frequency,
            num_time_steps=num_time_steps,
            normalize_delays=normalize_delays,
            out_type="torch",
        )
        assert isinstance(a_t, Tensor) and isinstance(tau, Tensor)
        lags = torch.arange(l_min, l_max + 1, dtype=tau.dtype, device=tau.device)  # [L]
        if tau.ndim == 3:
            tau_exp = tau.unsqueeze(1).unsqueeze(3)  # [R, 1, T, 1, P]
        else:
            tau_exp = tau
        # sinc(l - B * tau)
        x = lags.view(1, 1, 1, 1, 1, -1) - float(bandwidth) * tau_exp.unsqueeze(-1)
        # Normalized delays often give x=0. torch.sinc has a finite derivative there.
        sinc_vals = torch.sinc(x)
        h_t = torch.einsum("...ps,...pl->...sl", a_t, sinc_vals.to(a_t.dtype))
        if normalize:
            energy = h_t.abs().square().sum(dim=-1, keepdim=True).mean(dim=(1, 3, 4), keepdim=True)
            h_t = h_t / energy.masked_fill(energy == 0, 1).sqrt()
        if out_type == "numpy":
            return h_t.detach().cpu().numpy()
        return h_t
