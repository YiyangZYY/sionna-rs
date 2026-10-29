"""Spatial-consistency correlation matrices and their square roots.

Follows `sionna/phy/channel/tr38901/spatial_consistency.py` in Sionna 2.2.1
(kind a, plain PyTorch). TR 38.901 Eq. (7.4-5) correlates a random field over
terminal positions as `exp(-d / D)`; Section 7.6.3.4 forbids correlation
across link types, which `states` expresses. `LinkFields` draws the cluster and
ray random variables of a scenario's links through those matrices.
"""

import math

import torch
from torch import Tensor

__all__ = ["LinkFields", "correlated_uniform",
           "spatial_consistency_correlation_matrix", "spatial_consistency_matrix_sqrt"]


def spatial_consistency_correlation_matrix(
    distance_2d: Tensor,
    correlation_distance: Tensor | float,
    states: Tensor | None = None,
    per_terminal: bool = False,
) -> Tensor:
    """`exp(-d / D)` over all pairs of terminals, with a unit diagonal.

    :param distance_2d: pairwise horizontal distances [m], `[..., n, n]`.
    :param correlation_distance: the distance `D` [m] at which the correlation
        falls to `1/e`. It broadcasts against `distance_2d`, or, with
        `per_terminal`, holds one distance per terminal in its last axis; the
        pair then uses their geometric mean, which keeps the matrix symmetric.
    :param states: link-type labels `[..., n]`. Terminals whose labels differ
        are uncorrelated (Section 7.6.3.4).
    """
    d = distance_2d
    corr_dist = torch.as_tensor(correlation_distance, dtype=d.dtype, device=d.device)
    corr_dist = corr_dist.clamp_min(torch.finfo(d.dtype).tiny)
    if per_terminal:
        if corr_dist.dim() == 0 or corr_dist.shape[-1] != d.shape[-1]:
            raise ValueError(
                "a per-terminal correlation_distance must have one entry per terminal, "
                f"got {tuple(corr_dist.shape)} for {d.shape[-1]} terminals"
            )
        corr_dist = torch.sqrt(corr_dist.unsqueeze(-1) * corr_dist.unsqueeze(-2))

    corr = torch.exp(-d / corr_dist)
    if states is not None:
        same = states.unsqueeze(-1) == states.unsqueeze(-2)
        corr = torch.where(same, corr, torch.zeros_like(corr))
    eye = torch.eye(d.shape[-1], dtype=torch.bool, device=d.device)
    return torch.where(eye, torch.ones_like(corr), corr)


def spatial_consistency_matrix_sqrt(correlation_matrix: Tensor) -> Tensor:
    """A factor `L` with `L @ L.T == C`, for a `C` that may be singular.

    Co-located terminals correlate perfectly, which makes `C` positive
    *semi*definite and defeats Cholesky. Those matrices fall back to the
    symmetric eigendecomposition rather than to added jitter, so co-located
    terminals stay exactly tied to the same value of the random field.
    """
    c = correlation_matrix
    c = 0.5 * (c + c.transpose(-1, -2))
    n = c.shape[-1]
    chol, info = torch.linalg.cholesky_ex(c, check_errors=False)

    eye = torch.eye(n, dtype=torch.bool, device=c.device)
    perfect_off_diagonal = bool(
        ((c >= 1.0 - 10.0 * torch.finfo(c.dtype).eps) & (~eye)).any()
    )
    if bool((info == 0).all()) and not perfect_off_diagonal:
        return chol

    # Singular, so `eigh` instead. This path reads the matrix on the host, but
    # it is only reached for duplicate terminal positions.
    work = c.reshape(-1, n, n).to(torch.float64 if c.dtype == torch.float32 else c.dtype)
    eigenvalues, eigenvectors = torch.linalg.eigh(work)
    tolerance = max(1e-10, 1000.0 * torch.finfo(c.dtype).eps)
    if bool((eigenvalues < -tolerance).any()):
        raise RuntimeError("the correlation matrix is not positive semidefinite")
    scaled = eigenvectors * torch.sqrt(eigenvalues.clamp_min(0.0)).unsqueeze(-2)
    return (scaled @ eigenvectors.transpose(-1, -2)).to(c.dtype).reshape_as(c)


def correlated_uniform(
    shape,
    distance_2d: Tensor,
    correlation_distance: Tensor | float,
    states: Tensor | None = None,
    rank_correlation: bool = False,
    generator: torch.Generator | None = None,
) -> Tensor:
    """A uniform field over the UTs, correlated as `exp(-d / D)`.

    A Gaussian field is filtered over the UT positions and pushed through the
    standard normal CDF, which is the Gaussian copula of Section 7.6.3.1. The
    UT axis is the second-to-last one of `shape`.

    :param rank_correlation: treat `exp(-d / D)` as the target rank correlation
        of the uniforms rather than the correlation of the Gaussian field, and
        invert Pearson's arcsine relation to get there.
    """
    correlation = spatial_consistency_correlation_matrix(
        distance_2d, correlation_distance, states=states
    )
    if rank_correlation:
        correlation = 2.0 * torch.sin(torch.pi * correlation / 6.0)
    matrix_sqrt = spatial_consistency_matrix_sqrt(correlation)
    white = torch.randn(shape, dtype=distance_2d.dtype, device=distance_2d.device,
                        generator=generator)
    return 0.5 * torch.erfc(-(matrix_sqrt @ white) / math.sqrt(2.0))


class LinkFields:
    """The cluster- and ray-specific random draws of one scenario's links.

    Without spatial consistency each draw is independent and only shared among
    co-sited sectors. With it, the draws come from a field filtered over the UT
    positions, so nearby UTs in the same link state see nearly the same value
    (Sections 7.6.3.1 and 7.6.3.4). Two fields are kept: one for the continuous
    draws, and one for the discrete ones, which also stay fixed along a UT
    track.

    :param correlation_distances: the LoS, NLoS and O2I correlation distances
        [m] of this scenario (Table 7.6.3.1-2), needed only when `enabled`.
    """

    def __init__(self, scenario, enabled: bool, correlation_distances=None):
        self._scenario = scenario
        self._enabled = bool(enabled)
        self._correlation_distances = correlation_distances
        self._dtype = scenario._dtype
        self._device = scenario._device
        self._generator = scenario._generator
        self._field_sqrt: Tensor | None = None
        self._sign_field_sqrt: Tensor | None = None

    def topology_updated(self) -> None:
        """Refactorise the fields after a change to the topology."""
        if self._enabled:
            self._field_sqrt = self._correlation_sqrt()
            self._sign_field_sqrt = self._correlation_sqrt()

    def uniform(self, shape, use_sign_field: bool = False) -> Tensor:
        """A uniform draw on `(0, 1)`."""
        if not self._enabled:
            return self._scenario.share_by_bs_site(
                torch.rand(shape, dtype=self._dtype, device=self._device,
                           generator=self._generator)
            )
        gaussian = self.normal(shape, use_sign_field)
        eps = torch.finfo(self._dtype).eps
        return (0.5 * torch.erfc(-gaussian / math.sqrt(2.0))).clamp(eps, 1.0 - eps)

    def normal(self, shape, use_sign_field: bool = False) -> Tensor:
        """A standard normal draw."""
        white = torch.randn(shape, dtype=self._dtype, device=self._device,
                            generator=self._generator)
        return self._filter(white, use_sign_field)

    def binary_sign(self, shape) -> Tensor:
        """A draw from `{-1, +1}`."""
        if not self._enabled:
            draws = torch.randint(0, 2, shape, dtype=torch.int32, device=self._device,
                                  generator=self._generator)
            return self._scenario.share_by_bs_site((2 * draws - 1).to(self._dtype))
        one = torch.ones((), dtype=self._dtype, device=self._device)
        return torch.where(self.uniform(shape, use_sign_field=True) < 0.5, -one, one)

    def _filter(self, samples: Tensor, use_sign_field: bool) -> Tensor:
        """Filter a white field over the UTs, then share it within each BS site."""
        if not self._enabled:
            return self._scenario.share_by_bs_site(samples)
        matrix_sqrt = self._sign_field_sqrt if use_sign_field else self._field_sqrt
        if matrix_sqrt is None:
            matrix_sqrt = self._correlation_sqrt()
        batch_size, num_bs, num_ut = samples.shape[:3]
        tail = samples.shape[3:]
        filtered = matrix_sqrt @ samples.reshape(batch_size, num_bs, num_ut, -1)
        samples = filtered.reshape(batch_size, num_bs, num_ut, *tail)
        if use_sign_field:
            samples = self._share_within_track(samples)
        return self._scenario.share_by_bs_site(samples)

    def _share_within_track(self, samples: Tensor) -> Tensor:
        """Give every UT entry on one track the same discrete draw."""
        track_ids = getattr(self._scenario, "spatial_consistency_track_ids", None)
        if track_ids is None:
            return samples
        same_track = track_ids.unsqueeze(-1) == track_ids.unsqueeze(-2)
        representative = torch.argmax(same_track.to(torch.int64), dim=-1)
        batch_size, num_bs, num_ut = samples.shape[:3]
        tail = samples.shape[3:]
        index = representative.reshape(batch_size, 1, num_ut, *([1] * len(tail)))
        return torch.gather(samples, dim=2,
                            index=index.expand(batch_size, num_bs, num_ut, *tail))

    def _correlation_sqrt(self) -> Tensor:
        """The factor of the UT-by-UT correlation, per link state."""
        s = self._scenario
        correlation = spatial_consistency_correlation_matrix(
            s.matrix_ut_distance_2d.unsqueeze(1),
            s.broadcast_params(*self._correlation_distances),
            states=self._link_states(), per_terminal=True,
        )
        return spatial_consistency_matrix_sqrt(correlation)

    def _link_states(self) -> Tensor:
        """A label per link that separates LoS, NLoS, O2I and spatial region."""
        s = self._scenario
        indoor = s.indoor.unsqueeze(1).expand(-1, s.num_bs, -1)
        states = torch.where(s.los, torch.zeros_like(indoor, dtype=torch.int64),
                             torch.ones_like(indoor, dtype=torch.int64))
        if s.use_indoor_lsp_params:
            states = torch.where(indoor, torch.full_like(states, 2), states)
        return states + 3 * s.ut_spatial_region_ids.unsqueeze(1)
