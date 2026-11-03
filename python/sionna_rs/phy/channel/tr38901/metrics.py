"""Calibration metrics of TR 38.901 channels: delay and angle spreads, PRB singular values.

Follows `sionna/phy/channel/tr38901/metrics.py` in Sionna 2.2.1 (kind a,
plain PyTorch). These are the quantities TR 38.901 Section 7.8 calibrates
against: the power-weighted RMS delay spread, the circular angular spread
`sqrt(-2 ln |sum_n P_n exp(j phi_n)|)` (Annex A.1), both computed from the
rays a `RaysGenerator` drew, and the eigenvalues of a PRB's channel
covariance. Non-finite or non-positive powers are ignored throughout.

A precision is not chosen here: the inputs' own dtype is kept.
"""

import math

import torch
from torch import Tensor

__all__ = ["rms_delay_spread", "circular_angular_spread", "delay_spread_from_rays",
           "angular_spreads_from_rays", "prb_singular_values"]


def _real(value, like: Tensor | None = None) -> Tensor:
    if isinstance(value, Tensor):
        return value if like is None else value.to(like.dtype).to(like.device)
    if like is not None:
        return torch.as_tensor(value, dtype=like.dtype, device=like.device)
    return torch.as_tensor(value, dtype=torch.get_default_dtype())


def _fold_zenith(angle: Tensor) -> Tensor:
    """Fold a zenith angle [rad] into `[0, pi]`."""
    angle = torch.remainder(angle, 2.0 * math.pi)
    return torch.where(angle > math.pi, 2.0 * math.pi - angle, angle)


def rms_delay_spread(delays, powers) -> Tensor:
    """The power-weighted RMS spread of `delays` [s] over their last axis."""
    delays = _real(delays)
    powers = _real(powers, delays)
    powers = torch.where(torch.isfinite(powers) & (powers > 0.0), powers, 0.0)
    delays = torch.where(torch.isfinite(delays), delays, 0.0)
    total = powers.sum(dim=-1)
    safe_total = total.clamp_min(torch.finfo(powers.dtype).tiny)
    mean = (powers * delays).sum(dim=-1) / safe_total
    second = (powers * delays**2).sum(dim=-1) / safe_total
    spread = torch.sqrt((second - mean**2).clamp_min(0.0))
    return torch.where(total > 0.0, spread, torch.zeros_like(spread))


def circular_angular_spread(angles, powers) -> Tensor:
    """The circular angular spread [rad] of `angles` [rad] over their last axis."""
    angles = _real(angles)
    powers = _real(powers, angles)
    powers = torch.where(torch.isfinite(powers) & (powers > 0.0), powers, 0.0)
    angles = torch.where(torch.isfinite(angles), angles, 0.0)
    total = powers.sum(dim=-1)
    weights = powers / total.clamp_min(torch.finfo(powers.dtype).tiny).unsqueeze(-1)
    mean_abs = torch.sqrt((weights * torch.sin(angles)).sum(dim=-1) ** 2
                          + (weights * torch.cos(angles)).sum(dim=-1) ** 2)
    mean_abs = mean_abs.clamp(torch.finfo(powers.dtype).tiny, 1.0)
    # Round a resultant length a hair below one up to it: zero spread.
    tol = 1e-7 if powers.dtype == torch.float64 else 1e-6
    mean_abs = torch.where(mean_abs > 1.0 - tol, torch.ones_like(mean_abs), mean_abs)
    spread = torch.sqrt((-2.0 * torch.log(mean_abs)).clamp_min(0.0))
    return torch.where(total > 0.0, spread, torch.zeros_like(spread))


def _gather_serving(values: Tensor, serving: Tensor) -> Tensor:
    """`values[b, serving[b, u], u, ...]`: each UT's link to its serving BS."""
    batch_size, _, num_ut = values.shape[:3]
    serving = serving.to(torch.int64).to(values.device).reshape(batch_size, num_ut)
    batch = torch.arange(batch_size, device=values.device).unsqueeze(-1)
    ut = torch.arange(num_ut, device=values.device).unsqueeze(0)
    return values[batch, serving, ut]


def _los_weights(k_factor: Tensor, los: Tensor) -> tuple[Tensor, Tensor]:
    """How Eq. (7.5-30) splits a LoS link: diffuse scale `1 / (K + 1)`, LoS power `K / (K + 1)`."""
    los_k = los & torch.isfinite(k_factor)
    scale = torch.where(los_k, k_factor + 1.0, torch.ones_like(k_factor))
    los_power = torch.where(los_k, k_factor / (k_factor + 1.0).clamp_min(
        torch.finfo(k_factor.dtype).tiny), torch.zeros_like(k_factor))
    return scale, los_power


def _delay_spread_of_links(delays: Tensor, powers: Tensor, c_ds_ns: Tensor, k_factor: Tensor,
                           los: Tensor, include_los: bool, include_subclusters: bool) -> Tensor:
    """The delay spread of each link, `[links, clusters]` in."""
    valid = torch.isfinite(delays) & torch.isfinite(powers) & (powers > 0.0)
    diffuse = torch.where(valid, powers, torch.zeros_like(powers))
    adjusted = diffuse
    if include_los:
        scale, los_power = _los_weights(k_factor, los & valid.any(dim=-1))
        adjusted = adjusted / scale.unsqueeze(-1)
        # The LoS ray arrives with the first (shortest-delay) valid cluster.
        first = torch.argmax(valid.to(torch.int64), dim=-1)
        links = torch.arange(delays.shape[0], device=delays.device)
        adjusted[links, first] = adjusted[links, first] + los_power
    if not include_subclusters:
        return rms_delay_spread(torch.where(valid, delays, torch.zeros_like(delays)), adjusted)

    # Step 11: the two strongest clusters split 10/6/4 of their 20 rays over
    # three sub-clusters, at 0, 1.28 and 2.56 c_DS behind the cluster.
    split = (c_ds_ns > 0.0) & (valid.sum(dim=-1) >= 2)
    top = torch.topk(torch.where(valid, diffuse, torch.full_like(diffuse, -math.inf)),
                     k=min(2, powers.shape[-1]), dim=-1).indices
    strongest = torch.zeros_like(valid).scatter(-1, top, True) & split.unsqueeze(-1)
    fractions = torch.tensor([10.0, 6.0, 4.0], dtype=delays.dtype, device=delays.device) / 20.0
    offsets = torch.tensor([0.0, 1.28, 2.56], dtype=delays.dtype, device=delays.device)
    sub_delays = delays.unsqueeze(-1) + offsets * c_ds_ns.reshape(-1, 1, 1) * 1e-9
    unsplit = torch.cat([adjusted.unsqueeze(-1),
                         torch.zeros((*adjusted.shape, 2), dtype=adjusted.dtype,
                                     device=adjusted.device)], dim=-1)
    sub_powers = torch.where(strongest.unsqueeze(-1), adjusted.unsqueeze(-1) * fractions, unsplit)
    return rms_delay_spread(sub_delays.reshape(delays.shape[0], -1),
                            sub_powers.reshape(powers.shape[0], -1))


def delay_spread_from_rays(rays, lsp, scenario, serving: Tensor | None = None,
                           include_los_component: bool = True,
                           include_subclusters: bool = True) -> Tensor:
    """The RMS delay spread [s] of each link's rays, `[batch, num_bs, num_ut]`.

    :param rays, lsp, scenario: a `RaysGenerator` draw, its LSPs and scenario.
    :param serving: serving BS of each UT, `[batch, num_ut]`; then only the
        serving links are returned, `[batch, num_ut]`.
    :param include_los_component: add the LoS ray with its K-factor share.
    :param include_subclusters: split the two strongest clusters as Step 11 does.
    """
    delays, powers = rays.delays, rays.powers
    k_factor, los, c_ds = lsp.k_factor, scenario.los, scenario.get_param("cDS")
    out_shape = delays.shape[:3]
    if serving is not None:
        serving = torch.as_tensor(serving, device=delays.device)
        delays, powers = _gather_serving(delays, serving), _gather_serving(powers, serving)
        k_factor, los, c_ds = (_gather_serving(v.unsqueeze(-1), serving).squeeze(-1)
                               for v in (k_factor, los, c_ds))
        out_shape = delays.shape[:2]
    spread = _delay_spread_of_links(
        delays.reshape(-1, delays.shape[-1]), powers.reshape(-1, powers.shape[-1]),
        c_ds.reshape(-1), k_factor.reshape(-1), los.reshape(-1), include_los_component,
        include_subclusters)
    return spread.reshape(out_shape)


def _angular_spread_of_links(angles: Tensor, cluster_powers: Tensor, k_factor: Tensor,
                             los: Tensor, los_angle: Tensor, include_los: bool) -> Tensor:
    """The angular spread of each link, `[links, clusters, rays]` in."""
    valid = (torch.isfinite(cluster_powers) & (cluster_powers > 0.0)
             & torch.isfinite(angles).all(dim=-1))
    num_links, num_rays = angles.shape[0], angles.shape[-1]
    ray_angles = torch.where(torch.isfinite(angles), angles, 0.0).reshape(num_links, -1)
    # Each ray carries an equal share of its cluster's power.
    ray_powers = (torch.where(valid, cluster_powers, 0.0).unsqueeze(-1) / num_rays).expand_as(angles)
    if include_los:
        scale, los_power = _los_weights(k_factor, los)
        ray_powers = (ray_powers / scale.reshape(-1, 1, 1)).reshape(num_links, -1)
        ray_angles = torch.cat([ray_angles, los_angle.reshape(-1, 1)], dim=-1)
        ray_powers = torch.cat([ray_powers, los_power.reshape(-1, 1)], dim=-1)
    else:
        ray_powers = ray_powers.reshape(num_links, -1)
    return circular_angular_spread(ray_angles, ray_powers)


def angular_spreads_from_rays(rays, lsp, scenario, serving: Tensor | None = None,
                              include_los_component: bool = True) -> dict[str, Tensor]:
    """The circular ASD, ASA, ZSD and ZSA [rad] of each link's rays.

    Returns a dict keyed `"asd"`, `"asa"`, `"zsd"`, `"zsa"`, each
    `[batch, num_bs, num_ut]` (or `[batch, num_ut]` with `serving`; see
    `delay_spread_from_rays`). Zenith angles are folded into `[0, pi]` first.
    """
    powers, k_factor, los = rays.powers, lsp.k_factor, scenario.los
    los_angles = {"asd": torch.deg2rad(scenario.los_aod), "asa": torch.deg2rad(scenario.los_aoa),
                  "zsd": _fold_zenith(torch.deg2rad(scenario.los_zod)),
                  "zsa": _fold_zenith(torch.deg2rad(scenario.los_zoa))}
    angles = {"asd": rays.aod, "asa": rays.aoa, "zsd": _fold_zenith(rays.zod),
              "zsa": _fold_zenith(rays.zoa)}
    out_shape = powers.shape[:3]
    if serving is not None:
        serving = torch.as_tensor(serving, device=powers.device)
        powers = _gather_serving(powers, serving)
        k_factor, los = (_gather_serving(v.unsqueeze(-1), serving).squeeze(-1)
                         for v in (k_factor, los))
        angles = {k: _gather_serving(v, serving) for k, v in angles.items()}
        los_angles = {k: _gather_serving(v.unsqueeze(-1), serving).squeeze(-1)
                      for k, v in los_angles.items()}
        out_shape = powers.shape[:2]
    spreads = {}
    for key, value in angles.items():
        spreads[key] = _angular_spread_of_links(
            value.reshape(-1, value.shape[-2], value.shape[-1]),
            powers.reshape(-1, powers.shape[-1]), k_factor.reshape(-1), los.reshape(-1),
            los_angles[key].reshape(-1), include_los_component).reshape(out_shape)
    return spreads


def prb_singular_values(h: Tensor, tau: Tensor, carrier_frequency: float,
                        subcarrier_spacing: float, prb_num_subcarriers: int = 12,
                        prb_index: int | None = None) -> Tensor:
    """The eigenvalues [dB] of a PRB's channel covariance, largest first.

    The paths `h` `[..., num_rx_ant, num_tx_ant, num_paths]` with delays `tau`
    `[..., num_paths]` are turned into the frequency response over the PRB's
    subcarriers, `R = mean_k H_k H_k^H` is formed, and its eigenvalues are
    returned (the squared singular values of `H`, as in Section 7.8.2).
    `carrier_frequency` is unused, as in Sionna.
    """
    del carrier_frequency
    tau = tau.to(h.real.dtype).to(h.device)
    centre = 0.0 if prb_index is None else float(prb_index) * prb_num_subcarriers
    offsets = (torch.arange(prb_num_subcarriers, dtype=h.real.dtype, device=h.device)
               - (prb_num_subcarriers - 1.0) / 2.0 + centre) * subcarrier_spacing
    phase = torch.exp(-2j * math.pi * tau.unsqueeze(-2)
                      * offsets.reshape(*[1] * (tau.dim() - 1), prb_num_subcarriers, 1))
    response = (h.unsqueeze(-4) * phase.unsqueeze(-2).unsqueeze(-2)).sum(dim=-1)
    covariance = (response @ response.conj().transpose(-1, -2)).mean(dim=-3)
    eigenvalues = torch.linalg.eigvalsh(covariance).real.flip(-1)
    return 10.0 * torch.log10(eigenvalues.clamp_min(torch.finfo(eigenvalues.dtype).tiny))
