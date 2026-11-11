"""3GPP TR 38.901 Step 10 & Step 11 channel coefficient generation.

Follows `Topology` and `ChannelCoefficientsGenerator` in Sionna 2.2.1's
`sionna/phy/channel/tr38901/channel_coefficients.py` and `Rays` in `rays.py`
(plain PyTorch). Shared by `CDL` and the TR 38.901 system-level models.
"""

from dataclasses import dataclass
import math

import torch
from torch import Tensor, nn

__all__ = ["Rays", "Topology", "ChannelCoefficientsGenerator"]

SPEED_OF_LIGHT = 299_792_458.0


@dataclass
class Rays:
    """Cluster delays, powers, ray arrival/departure angles and XPR.

    The optional fields come from the system-level `RaysGenerator`:
    `phases` the Step 10 initial phases (drawn here when `None`),
    `strongest_clusters` the two clusters Step 11 splits into sub-clusters
    (the two most powerful when `None`), and the blockage of Section 7.6.4:
    `blockage_loss_db` per ray, `[..., num_clusters, num_rays]`, applied here
    as an amplitude unless `blockage_in_powers` says it is already in
    `powers`, and `los_blockage_loss_db` for the LoS ray, `[batch, tx, rx]`.
    """

    delays: Tensor
    powers: Tensor
    aoa: Tensor
    aod: Tensor
    zoa: Tensor
    zod: Tensor
    xpr: Tensor
    phases: Tensor | None = None
    strongest_clusters: Tensor | None = None
    blockage_loss_db: Tensor | None = None
    blockage_in_powers: bool = False
    los_blockage_loss_db: Tensor | None = None


@dataclass
class Topology:
    """Network geometry, velocities, orientations and LoS angles."""

    velocities: Tensor
    moving_end: str
    los_aoa: Tensor
    los_aod: Tensor
    los_zoa: Tensor
    los_zod: Tensor
    los: Tensor
    distance_3d: Tensor
    tx_orientations: Tensor
    rx_orientations: Tensor


class ChannelCoefficientsGenerator(nn.Module):
    """Implements 3GPP TR 38.901 Section 7.5 Steps 10 and 11.

    Outputs `(h, delays)` with:
    - `h`: `[batch, num_tx, num_rx, num_paths, num_rx_ant, num_tx_ant, num_time_samples]`
    - `delays`: `[batch, num_tx, num_rx, num_paths]`
    """

    def __init__(self, carrier_frequency: float, tx_array, rx_array,
                 subclustering: bool = False,
                 dtype: torch.dtype = torch.complex64,
                 device: torch.device | str | None = None,
                 generator: torch.Generator | None = None):
        super().__init__()
        self._cdtype = dtype if dtype.is_complex else (
            torch.complex128 if dtype == torch.float64 else torch.complex64
        )
        self._rdtype = self._cdtype.to_real()
        self._tx_array = tx_array
        self._rx_array = rx_array
        self._subclustering = bool(subclustering)
        self._generator = generator

        self.register_buffer("_lambda_0",
                             torch.tensor(SPEED_OF_LIGHT / float(carrier_frequency),
                                          dtype=self._rdtype, device=device),
                             persistent=False)
        self.register_buffer("_sub_cl_1_ind",
                             torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 18, 19],
                                          dtype=torch.int64, device=device),
                             persistent=False)
        self.register_buffer("_sub_cl_2_ind",
                             torch.tensor([8, 9, 10, 11, 16, 17],
                                          dtype=torch.int64, device=device),
                             persistent=False)
        self.register_buffer("_sub_cl_3_ind",
                             torch.tensor([12, 13, 14, 15],
                                          dtype=torch.int64, device=device),
                             persistent=False)
        self.register_buffer("_sub_cl_delay_offsets",
                             torch.tensor([0.0, 1.28, 2.56], dtype=self._rdtype, device=device),
                             persistent=False)
        self.register_buffer("_v1_const",
                             torch.tensor([0.0, 0.0, 1.0], dtype=self._rdtype, device=device),
                             persistent=False)
        self.register_buffer("_v2_const",
                             torch.tensor([1.0 + 0.0j, 1.0j, 0.0], dtype=self._cdtype, device=device),
                             persistent=False)
        self.register_buffer("_h_phase_los_const",
                             torch.tensor([[1.0, 0.0], [0.0, -1.0]], dtype=self._cdtype, device=device),
                             persistent=False)

        if tx_array.polarization == "dual":
            g_tx = torch.zeros(tx_array.num_ant, dtype=torch.int64, device=device)
            g_tx[tx_array.ant_ind_pol2] = 1
            self.register_buffer("_gather_ind_tx", g_tx, persistent=False)
        else:
            self.register_buffer("_gather_ind_tx", None, persistent=False)

        if rx_array.polarization == "dual":
            g_rx = torch.zeros(rx_array.num_ant, dtype=torch.int64, device=device)
            g_rx[rx_array.ant_ind_pol2] = 1
            self.register_buffer("_gather_ind_rx", g_rx, persistent=False)
        else:
            self.register_buffer("_gather_ind_rx", None, persistent=False)

    def forward(self, num_time_samples: int, sampling_frequency: float,
                k_factor: Tensor, rays: Rays, topology: Topology,
                c_ds: Tensor | None = None, debug: bool = False):
        dev = self._lambda_0.device
        t = torch.arange(num_time_samples, dtype=self._rdtype, device=dev) / float(sampling_frequency)
        if rays.phases is None:
            phi = (torch.rand((*rays.aoa.shape, 4), dtype=self._rdtype, device=dev,
                              generator=self._generator) * (2.0 * math.pi) - math.pi)
        else:
            phi = rays.phases.to(dtype=self._rdtype, device=dev)

        h, delays = self._step_11(phi, topology, k_factor, rays, t, c_ds)
        return (h, delays, phi, t) if debug else (h, delays)

    @staticmethod
    def _unit_sphere_vector(theta: Tensor, phi: Tensor) -> Tensor:
        return torch.stack([
            torch.sin(theta) * torch.cos(phi),
            torch.sin(theta) * torch.sin(phi),
            torch.cos(theta),
        ], dim=-1).unsqueeze(-1)

    @staticmethod
    def _forward_rotation_matrix(orientations: Tensor) -> Tensor:
        a, b, c = orientations[..., 0], orientations[..., 1], orientations[..., 2]
        ca, sa = torch.cos(a), torch.sin(a)
        cb, sb = torch.cos(b), torch.sin(b)
        cc, sc = torch.cos(c), torch.sin(c)
        row_1 = torch.stack([ca * cb, ca * sb * sc - sa * cc, ca * sb * cc + sa * sc], dim=-1)
        row_2 = torch.stack([sa * cb, sa * sb * sc + ca * cc, sa * sb * cc - ca * sc], dim=-1)
        row_3 = torch.stack([-sb, cb * sc, cb * cc], dim=-1)
        return torch.stack([row_1, row_2, row_3], dim=-2)

    def _rot_pos(self, orientations: Tensor, positions: Tensor) -> Tensor:
        return torch.matmul(self._forward_rotation_matrix(orientations), positions)

    def _gcs_to_lcs(self, orientations: Tensor, theta: Tensor, phi: Tensor) -> tuple[Tensor, Tensor]:
        rho_hat = self._unit_sphere_vector(theta, phi)
        rot_inv = self._forward_rotation_matrix(orientations).mT
        rot_rho = torch.matmul(rot_inv, rho_hat)
        v1 = self._v1_const.reshape([1] * (rot_rho.dim() - 1) + [3])
        v2 = self._v2_const.reshape([1] * (rot_rho.dim() - 1) + [3])
        z = torch.matmul(v1, rot_rho).clamp(-1.0, 1.0)
        theta_p = torch.acos(z).squeeze(-1).squeeze(-1)
        phi_p = torch.angle(torch.matmul(v2, rot_rho.to(self._cdtype))).squeeze(-1).squeeze(-1)
        return theta_p, phi_p

    @staticmethod
    def _compute_psi(orientations: Tensor, theta: Tensor, phi: Tensor) -> Tensor:
        a, b, c = orientations[..., 0], orientations[..., 1], orientations[..., 2]
        dphi = phi - a
        real = (torch.sin(c) * torch.cos(theta) * torch.sin(dphi)
                + torch.cos(c) * (torch.cos(b) * torch.sin(theta)
                                  - torch.sin(b) * torch.cos(theta) * torch.cos(dphi)))
        imag = torch.sin(c) * torch.cos(dphi) + torch.sin(b) * torch.cos(c) * torch.sin(dphi)
        return torch.angle(torch.complex(real, imag))

    def _l2g_response(self, f_prime: Tensor, orientations: Tensor,
                      theta: Tensor, phi: Tensor) -> Tensor:
        psi = self._compute_psi(orientations, theta, phi)
        cp, sp = torch.cos(psi), torch.sin(psi)
        row1 = torch.stack([cp, -sp], dim=-1)
        row2 = torch.stack([sp, cp], dim=-1)
        return torch.matmul(torch.stack([row1, row2], dim=-2), f_prime.unsqueeze(-1))

    @staticmethod
    def _cis(angle: Tensor) -> Tensor:
        """Unit-magnitude complex exponential `exp(j * angle)`."""
        return torch.complex(torch.cos(angle), torch.sin(angle))

    def _phase_matrix(self, phi: Tensor, rays: Rays) -> Tensor:
        xpr_scale = torch.sqrt(1.0 / rays.xpr)
        e0 = self._cis(phi[..., 0])
        e3 = self._cis(phi[..., 3])
        e1 = xpr_scale * self._cis(phi[..., 1])
        e2 = xpr_scale * self._cis(phi[..., 2])
        return torch.stack([e0, e1, e2, e3], dim=-1).reshape(*e0.shape, 2, 2)

    def _doppler_matrix(self, topology: Topology, aoa: Tensor, aod: Tensor,
                        zoa: Tensor, zod: Tensor, t: Tensor) -> Tensor:
        v_bar = topology.velocities.unsqueeze(-1)
        v_bar = v_bar.unsqueeze(1) if topology.moving_end == "rx" else v_bar.unsqueeze(2)
        v_bar = v_bar.unsqueeze(-3).unsqueeze(-3)
        direction = (self._unit_sphere_vector(zoa, aoa) if topology.moving_end == "rx"
                     else self._unit_sphere_vector(zod, aod))
        exp_arg = (2.0 * math.pi / self._lambda_0) * (direction * v_bar).sum(dim=-2) * t
        return self._cis(exp_arg)

    def _array_offsets(self, topology: Topology, aoa: Tensor, aod: Tensor,
                       zoa: Tensor, zod: Tensor) -> Tensor:
        r_rx = self._unit_sphere_vector(zoa, aoa).squeeze(-1).unsqueeze(-2)
        r_tx = self._unit_sphere_vector(zod, aod).squeeze(-1).unsqueeze(-2)
        d_tx = self._rot_pos(
            topology.tx_orientations.unsqueeze(2),
            self._tx_array.ant_pos.to(self._rdtype).reshape(1, 1, -1, 3, 1),
        ).squeeze(-1).unsqueeze(2).unsqueeze(3).unsqueeze(4)
        d_rx = self._rot_pos(
            topology.rx_orientations.unsqueeze(2),
            self._rx_array.ant_pos.to(self._rdtype).reshape(1, 1, -1, 3, 1),
        ).squeeze(-1).unsqueeze(1).unsqueeze(3).unsqueeze(4)
        d_rx = d_rx.expand(-1, r_rx.shape[1], -1, -1, -1, -1, -1)

        k0 = 2.0 * math.pi / self._lambda_0
        e_rx = self._cis(k0 * (r_rx * d_rx).sum(dim=-1, keepdim=True))
        e_tx = self._cis(k0 * (r_tx * d_tx).sum(dim=-1)).unsqueeze(-2)
        return e_rx * e_tx

    def _field_matrix(self, topology: Topology, aoa: Tensor, aod: Tensor,
                      zoa: Tensor, zod: Tensor, h_phase: Tensor) -> Tensor:
        tx_o = topology.tx_orientations
        tx_o = tx_o.reshape(tx_o.shape[0], tx_o.shape[1], 1, 1, 1, tx_o.shape[-1])
        zod_p, aod_p = self._gcs_to_lcs(tx_o, zod, aod)

        rx_o = topology.rx_orientations
        rx_o = rx_o.reshape(rx_o.shape[0], 1, rx_o.shape[1], 1, 1, rx_o.shape[-1])
        zoa_p, aoa_p = self._gcs_to_lcs(rx_o, zoa, aoa)

        if callable(getattr(self._tx_array, "element_field", None)):
            # Per-port fields (a handheld array), [num_ant, ...] in the LCS.
            f_tx = self._l2g_response(self._tx_array.element_field(zod_p, aod_p), tx_o, zod, aod)
            f_tx_arr = torch.matmul(h_phase, f_tx.to(self._cdtype))
        else:
            f_tx_1 = self._l2g_response(torch.stack(self._tx_array.ant_pol1.field(zod_p, aod_p), dim=-1),
                                        tx_o, zod, aod).to(self._cdtype)
            pol1_tx = torch.matmul(h_phase, f_tx_1)
            if self._tx_array.polarization == "single":
                f_tx_arr = pol1_tx.unsqueeze(0).expand(self._tx_array.num_ant, *pol1_tx.shape)
            else:
                f_tx_2 = self._l2g_response(torch.stack(self._tx_array.ant_pol2.field(zod_p, aod_p), dim=-1),
                                            tx_o, zod, aod).to(self._cdtype)
                pol2_tx = torch.matmul(h_phase, f_tx_2)
                f_tx_arr = torch.stack([pol1_tx, pol2_tx], dim=0)[self._gather_ind_tx]

        if callable(getattr(self._rx_array, "element_field", None)):
            f_rx_arr = self._l2g_response(self._rx_array.element_field(zoa_p, aoa_p), rx_o, zoa,
                                          aoa).to(self._cdtype)
        else:
            f_rx_1 = self._l2g_response(torch.stack(self._rx_array.ant_pol1.field(zoa_p, aoa_p), dim=-1),
                                        rx_o, zoa, aoa).to(self._cdtype)
            if self._rx_array.polarization == "single":
                f_rx_arr = f_rx_1.unsqueeze(0).expand(self._rx_array.num_ant, *f_rx_1.shape)
            else:
                f_rx_2 = self._l2g_response(torch.stack(self._rx_array.ant_pol2.field(zoa_p, aoa_p), dim=-1),
                                            rx_o, zoa, aoa).to(self._cdtype)
                f_rx_arr = torch.stack([f_rx_1, f_rx_2], dim=0)[self._gather_ind_rx]

        h_field = (f_rx_arr.unsqueeze(1) * f_tx_arr.unsqueeze(0)).sum(dim=(-2, -1))
        return h_field.permute(*range(2, h_field.dim()), 0, 1)

    @staticmethod
    def _contract_rays(h_fa: Tensor, h_dop: Tensor) -> Tensor:
        """Sum `h_fa[..., r, rx_ant, tx_ant] * h_dop[..., r, t]` over rays `r`
        via batched GEMM without materialising the 8D per-ray time tensor."""
        *lead, num_rays, n_rx, n_tx = h_fa.shape
        num_t = h_dop.shape[-1]
        a = h_fa.reshape(*lead, num_rays, n_rx * n_tx).mT  # [..., n_rx*n_tx, R]
        out = torch.matmul(a, h_dop)  # [..., n_rx*n_tx, T]
        return out.reshape(*lead, n_rx, n_tx, num_t)

    def _step_11_nlos_and_reduce(self, phi: Tensor, topology: Topology, rays: Rays,
                                 t: Tensor, c_ds: Tensor | None) -> tuple[Tensor, Tensor]:
        h_phase = self._phase_matrix(phi, rays)
        h_field = self._field_matrix(topology, rays.aoa, rays.aod, rays.zoa, rays.zod, h_phase)
        h_array = self._array_offsets(topology, rays.aoa, rays.aod, rays.zoa, rays.zod)
        h_doppler = self._doppler_matrix(topology, rays.aoa, rays.aod, rays.zoa, rays.zod, t)
        h_fa = h_field * h_array  # [B, tx, rx, C, R, n_rx, n_tx]
        if rays.blockage_loss_db is not None and not rays.blockage_in_powers:
            h_doppler = h_doppler * self._amplitude(rays.blockage_loss_db, h_doppler.dim())
        num_rays = h_fa.shape[4]
        p_scale = torch.sqrt(rays.powers / num_rays)
        h_doppler = h_doppler * p_scale.unsqueeze(-1).unsqueeze(-1)

        if self._subclustering:
            assert c_ds is not None
            if rays.strongest_clusters is None:
                strongest = torch.argsort(rays.powers, dim=-1, descending=True)
            else:
                # Chosen before blockage weakened them; the rest by power.
                rest = rays.powers.scatter(-1, rays.strongest_clusters, -math.inf)
                rest = torch.argsort(rest, dim=-1, descending=True)[..., :-2]
                strongest = torch.cat([rays.strongest_clusters, rest], dim=-1)
            s2, s_rest = strongest[..., :2], strongest[..., 2:]
            d_sorted = torch.gather(rays.delays, dim=3, index=strongest)
            offsets = self._sub_cl_delay_offsets.reshape([1] * (d_sorted.dim() - 1) + [-1, 1])
            d_sub = (d_sorted[..., :2].unsqueeze(-2) + offsets * c_ds.unsqueeze(-1).unsqueeze(-1))
            d_sub = d_sub.reshape(*d_sub.shape[:-2], -1)

            def _gather_cl(tensor: Tensor, idx: Tensor) -> Tensor:
                e = idx.reshape(*idx.shape, *([1] * (tensor.dim() - idx.dim())))
                return torch.gather(tensor, dim=3, index=e.expand(-1, -1, -1, -1, *tensor.shape[4:]))

            fa_s, dop_s = _gather_cl(h_fa, s2), _gather_cl(h_doppler, s2)
            fa_w, dop_w = _gather_cl(h_fa, s_rest), _gather_cl(h_doppler, s_rest)
            h_nlos = torch.cat([
                self._contract_rays(fa_s[:, :, :, :, self._sub_cl_1_ind],
                                    dop_s[:, :, :, :, self._sub_cl_1_ind]),
                self._contract_rays(fa_s[:, :, :, :, self._sub_cl_2_ind],
                                    dop_s[:, :, :, :, self._sub_cl_2_ind]),
                self._contract_rays(fa_s[:, :, :, :, self._sub_cl_3_ind],
                                    dop_s[:, :, :, :, self._sub_cl_3_ind]),
                self._contract_rays(fa_w, dop_w),
            ], dim=3)
            delays_nlos = torch.cat([d_sub, d_sorted[..., 2:]], dim=3)
        else:
            h_nlos = self._contract_rays(h_fa, h_doppler)
            delays_nlos = rays.delays

        ind = torch.argsort(delays_nlos, dim=-1)
        delays_nlos = torch.gather(delays_nlos, dim=3, index=ind)
        e_ind = ind.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1).expand(-1, -1, -1, -1, *h_nlos.shape[4:])
        h_nlos = torch.gather(h_nlos, dim=3, index=e_ind)
        return h_nlos, delays_nlos

    def _step_11_los(self, topology: Topology, t: Tensor) -> Tensor:
        aoa = topology.los_aoa.unsqueeze(3).unsqueeze(4)
        zoa = topology.los_zoa.unsqueeze(3).unsqueeze(4)
        aod = topology.los_aod.unsqueeze(3).unsqueeze(4)
        zod = topology.los_zod.unsqueeze(3).unsqueeze(4)

        h_phase = self._h_phase_los_const.reshape(1, 1, 1, 1, 1, 2, 2)
        h_field = self._field_matrix(topology, aoa, aod, zoa, zod, h_phase).squeeze(4).unsqueeze(-1)
        h_array = self._array_offsets(topology, aoa, aod, zoa, zod).squeeze(4).unsqueeze(-1)
        h_doppler = self._doppler_matrix(topology, aoa, aod, zoa, zod, t).unsqueeze(4)
        d3d = topology.distance_3d
        delay_phase = (-2.0 * math.pi / self._lambda_0) * d3d
        h_delay = self._cis(delay_phase).unsqueeze(3).unsqueeze(4).unsqueeze(5).unsqueeze(6)
        return h_field * h_array * h_doppler * h_delay

    def _amplitude(self, loss_db: Tensor, ndim: int) -> Tensor:
        """The amplitude factor of a loss [dB], padded to `ndim` dimensions."""
        amplitude = torch.pow(10.0, -loss_db / 20.0).to(self._cdtype)
        return amplitude.reshape(*amplitude.shape, *([1] * (ndim - amplitude.dim())))

    def _step_11(self, phi: Tensor, topology: Topology, k_factor: Tensor,
                 rays: Rays, t: Tensor, c_ds: Tensor | None) -> tuple[Tensor, Tensor]:
        h_nlos, delays_nlos = self._step_11_nlos_and_reduce(phi, topology, rays, t, c_ds)
        h_los_comp = self._step_11_los(topology, t)
        if rays.los_blockage_loss_db is not None:
            h_los_comp = h_los_comp * self._amplitude(rays.los_blockage_loss_db, h_los_comp.dim())

        kf = k_factor
        for _ in range(h_los_comp.dim() - kf.dim()):
            kf = kf.unsqueeze(-1)
        h_los_scaled = h_los_comp * torch.sqrt(kf / (kf + 1.0))
        h_nlos_scaled = h_nlos * torch.sqrt(1.0 / (kf + 1.0))
        h_los = torch.cat([h_los_scaled + h_nlos_scaled[:, :, :, 0:1, ...],
                           h_nlos_scaled[:, :, :, 1:, ...]], dim=3)
        los_ind = topology.los.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        return torch.where(los_ind, h_los, h_nlos), delays_nlos
