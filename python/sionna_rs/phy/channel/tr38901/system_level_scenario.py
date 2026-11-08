"""The geometry and link state shared by every TR 38.901 system-level scenario.

Follows `SystemLevelScenario` in Sionna 2.2.1's
`sionna/phy/channel/tr38901/system_level_scenario.py` (kind a, plain PyTorch).
A scenario holds the topology (UT and BS positions, orientations, velocities,
indoor state), derives the distances, the LoS angles and the LoS state from it,
and serves the per-link parameters of Table 7.5-6 to `LSPGenerator` and
`RaysGenerator`.

Unlike Sionna this class keeps plain tensors rather than pre-allocated buffers:
the CUDA-graph work in this project lives in `links/`, so the scenario is free
to be re-created whenever its shapes change.
"""

import math
from numbers import Real

import torch
from torch import Tensor, nn

from sionna_rs.phy.channel.tr38901.link_parameters import LinkParameters
from sionna_rs.phy.channel.tr38901.spatial_consistency import correlated_uniform
from sionna_rs.phy.channel.utils import rad_2_deg, wrap_angle_0_360

__all__ = ["SystemLevelScenario"]

# The correlation distance of the LoS state itself, per scenario (Table 7.6.3.1-2).
# InF derives its own from the clutter size.
_LOS_STATE_CORR_DIST = {"umi": 50.0, "uma": 50.0, "rma": 60.0, "inh": 10.0}
# The correlation distance of the indoor depth (Section 7.6.3.1).
_INDOOR_DEPTH_CORR_DIST = 25.0


class SystemLevelScenario(nn.Module):
    """Base class of the UMa, UMi, RMa, InH and InF scenarios.

    A subclass names its parameter files, its LoS probability, its indoor
    depth range and its number of rays per cluster, and computes the LSP
    log-means, log-stds and the basic path loss for the current topology.
    """

    # Scenario family, which selects the spatial-consistency distances.
    KIND = ""
    # Which UTs sit in a car, `[batch, num_ut]`. Only RMa has cars.
    in_car = None

    def __init__(
        self,
        carrier_frequency: float,
        o2i_model: str,
        ut_array,
        bs_array,
        direction: str,
        enable_pathloss: bool = True,
        enable_shadow_fading: bool = True,
        spatial_consistency: bool = False,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str | None = None,
        generator: torch.Generator | None = None,
        spec_version: str = "19.2",
    ):
        super().__init__()
        if o2i_model not in ("low", "high"):
            raise ValueError(f"o2i_model must be 'low' or 'high', got {o2i_model!r}")
        if direction not in ("uplink", "downlink"):
            raise ValueError(f"direction must be 'uplink' or 'downlink', got {direction!r}")
        if dtype not in (torch.float32, torch.float64):
            raise ValueError(f"dtype must be float32 or float64, got {dtype}")

        self._dtype = dtype
        self._device = torch.device(device) if device is not None else torch.device("cpu")
        self._generator = generator
        self.o2i_model = o2i_model
        self.direction = direction
        self.ut_array = ut_array
        self.bs_array = bs_array
        self.pathloss_enabled = bool(enable_pathloss)
        self.shadow_fading_enabled = bool(enable_shadow_fading)
        self.spatial_consistency_enabled = bool(spatial_consistency)
        self.spec_version = spec_version
        self._carrier_frequency = float(carrier_frequency)
        # Below 6 GHz, UMi and UMa keep the Table 7.4.3-3 penetration model,
        # whose indoor depth is drawn per link rather than per UT.
        self._legacy_o2i = self.KIND in ("umi", "uma") and self._carrier_frequency < 6e9

        self._params = LinkParameters(self.los_parameter_file, self.nlos_parameter_file,
                                      self.o2i_parameter_file, spec_version)
        self.__fc_ghz_lsp = None  # built on first use by `_fc_ghz_lsp`

        # The topology, which `set_topology` fills in. Everything derived from
        # it is a public attribute too, assigned where it is computed below.
        for name in ("ut_loc", "bs_loc", "bs_virtual_loc", "ut_orientations",
                     "bs_orientations", "ut_velocities", "indoor", "bs_site_ids",
                     "ut_spatial_region_ids"):
            setattr(self, name, None)
        self._requested_los = None
        self._raw_distance_2d_in = None
        self._explicit_bs_site_ids = False

    # ------------------------------------------------------------------ setup

    @property
    def carrier_frequency(self) -> float:
        return self._carrier_frequency

    @property
    def wavelength(self) -> float:
        return 299_792_458.0 / self._carrier_frequency

    @property
    def use_indoor_lsp_params(self) -> bool:
        """Indoor links take the scenario's own O2I parameter table."""
        return True

    @property
    def indoor_links_can_be_los(self) -> bool:
        """Indoor links keep the LoS condition sampled for their outdoor part."""
        return False

    @property
    def indoor_links_use_o2i_zenith_model(self) -> bool:
        """Indoor links take the O2I rules for the zenith angles of Step 7."""
        return True

    @property
    def o2i_pathloss_enabled(self) -> bool:
        return True

    @property
    def native_indoor(self) -> bool:
        """The whole scenario is indoors (InH, InF).

        Every UT must then be indoor, every link lies entirely inside, and all
        UTs share one spatial-correlation region.
        """
        return False

    @property
    def los_state_correlation_distance(self) -> Tensor:
        """The correlation distance of the LoS state [m] (Table 7.6.3.1-2)."""
        if self.KIND not in _LOS_STATE_CORR_DIST:
            raise ValueError(f"no LoS-state correlation distance for scenario {self.KIND!r}")
        return self._real(_LOS_STATE_CORR_DIST[self.KIND])

    # Named by the subclass.
    los_parameter_file = ""
    nlos_parameter_file = ""
    o2i_parameter_file = ""

    @property
    def rays_per_cluster(self) -> int:
        raise NotImplementedError

    @property
    def los_probability(self) -> Tensor:
        """Probability of each link being LoS, `[batch, num_bs, num_ut]`."""
        raise NotImplementedError

    @property
    def min_2d_in(self) -> Tensor:
        """Smallest indoor depth of an indoor UT [m]."""
        raise NotImplementedError

    @property
    def max_2d_in(self) -> Tensor:
        """Largest indoor depth of an indoor UT [m]."""
        raise NotImplementedError

    def clip_carrier_frequency_lsp(self, fc: Tensor) -> Tensor:
        """The carrier frequency [GHz] clipped to the LSP table's valid range."""
        raise NotImplementedError

    def _compute_lsp_log_mean_std(self) -> None:
        """Set `_lsp_log_mean`, `_lsp_log_std` and `_zod_offset`."""
        raise NotImplementedError

    def _compute_pathloss_basic(self) -> None:
        """Set `_pl_b`, the basic path loss [dB] of Section 7.4.1."""
        raise NotImplementedError

    # --------------------------------------------------------------- topology

    def set_topology(
        self,
        ut_loc: Tensor | None = None,
        bs_loc: Tensor | None = None,
        ut_orientations: Tensor | None = None,
        bs_orientations: Tensor | None = None,
        ut_velocities: Tensor | None = None,
        in_state: Tensor | None = None,
        los: bool | str | Tensor | None = None,
        bs_virtual_loc: Tensor | None = None,
        bs_site_ids: Tensor | None = None,
        distance_2d_in: Tensor | None = None,
        ut_spatial_region_ids: Tensor | None = None,
    ) -> bool:
        """Set the network geometry and derive everything that follows from it.

        An argument left as `None` keeps its previous value, and raises if it
        was never given. Returns whether anything was updated.

        :param ut_loc, bs_loc: positions [m], `[batch, num_ut, 3]` and
            `[batch, num_bs, 3]`.
        :param ut_orientations, bs_orientations: array orientations [rad].
        :param ut_velocities: UT velocity vectors [m/s].
        :param in_state: `True` where a UT is indoor, `[batch, num_ut]`.
        :param los: `True`/`False` forces the LoS state of every outdoor link,
            a bool tensor sets it per link, and `"random"` resamples it.
        :param bs_virtual_loc: per-UT BS positions [m] for wraparound,
            `[batch, num_bs, num_ut, 3]`; defaults to `bs_loc`.
        :param bs_site_ids: site of each BS. Co-sited sectors share their
            site-level random draws. Defaults to grouping identical positions.
        :param distance_2d_in: pre-drawn indoor depth [m], `[batch, num_ut]`
            (or `[batch, num_bs, num_ut]` for the legacy sub-6-GHz model).
        :param ut_spatial_region_ids: correlation region of each UT. Random
            fields do not correlate across regions. Defaults to a 3 m floor
            grid for indoor UTs.
        """
        if ut_loc is None and self.ut_loc is None:
            raise RuntimeError("ut_loc is None and was not set before")
        updated = False

        if ut_loc is not None:
            self.ut_loc = self._real(ut_loc)
            updated = True
        if bs_loc is not None:
            self.bs_loc = self._real(bs_loc)
            self.bs_virtual_loc = self.bs_loc.unsqueeze(2).expand(-1, -1, self.num_ut, -1)
            updated = True
        elif self.bs_loc is None:
            raise RuntimeError("bs_loc is None and was not set before")
        if bs_virtual_loc is not None:
            self.bs_virtual_loc = self._real(bs_virtual_loc)
            updated = True
        for name, value in (("ut_orientations", ut_orientations),
                            ("bs_orientations", bs_orientations),
                            ("ut_velocities", ut_velocities)):
            if value is not None:
                setattr(self, name, self._real(value))
            elif getattr(self, name) is None:
                raise RuntimeError(f"{name} is None and was not set before")

        if in_state is not None:
            in_state = torch.as_tensor(in_state, device=self._device)
            if in_state.dtype != torch.bool:
                raise TypeError("in_state must be a bool tensor")
            if in_state.shape != self.ut_loc.shape[:2]:
                raise ValueError("in_state must have shape [batch, num_ut]")
            if self.native_indoor and not bool(in_state.all()):
                raise ValueError(f"every UT of an {type(self).__name__} must be indoor")
            self.indoor = in_state
            updated = True
        elif self.indoor is None:
            raise RuntimeError("in_state is None and was not set before")

        if bs_site_ids is not None:
            self.bs_site_ids = self._per_bs_ids(bs_site_ids, "bs_site_ids")
            self._explicit_bs_site_ids = True
            updated = True
        if ut_spatial_region_ids is not None:
            self.ut_spatial_region_ids = self._per_ut_ids(ut_spatial_region_ids,
                                                   "ut_spatial_region_ids")
            updated = True
        elif self.ut_spatial_region_ids is None and self.native_indoor:
            self.ut_spatial_region_ids = torch.zeros_like(self.indoor, dtype=torch.int64)
        elif self.ut_spatial_region_ids is None:
            # One region per 3 m floor, which separates floors but not buildings.
            floors = torch.round((self.h_ut - 1.5) / 3.0).to(torch.int64)
            self.ut_spatial_region_ids = torch.where(self.indoor, floors,
                                              torch.zeros_like(floors))

        if distance_2d_in is not None and self.native_indoor:
            raise ValueError(f"distance_2d_in does not apply to {type(self).__name__}, "
                             "whose links lie entirely indoors")
        if los is not None or distance_2d_in is not None:
            updated = True
        if los is not None:
            self._requested_los = None if los == "random" else self._requested_los_state(los)

        if updated:
            self._compute_distances_and_angles()
            self._compute_bs_site_representatives()
            self._sample_indoor_distance(distance_2d_in)
            self._sample_los()
            self._compute_lsp_log_mean_std()
            self._compute_pathloss_basic()
        return updated

    def _real(self, value) -> Tensor:
        return torch.as_tensor(value, dtype=self._dtype, device=self._device)

    @property
    def _fc_ghz_lsp(self) -> Tensor:
        """The carrier frequency [GHz] clipped to the LSP tables' range, as a
        tensor made once: `get_param` reads it on every call, and building it
        each time would block on a host-to-device copy."""
        if self.__fc_ghz_lsp is None:
            fc = self._real(self._carrier_frequency / 1e9)
            self.__fc_ghz_lsp = self.clip_carrier_frequency_lsp(fc)
        return self.__fc_ghz_lsp

    def _per_bs_ids(self, value, name: str) -> Tensor:
        ids = torch.as_tensor(value, dtype=torch.int64, device=self._device)
        if ids.dim() == 1:
            ids = ids.unsqueeze(0).expand(self.batch_size, -1)
        if ids.shape != self.bs_loc.shape[:2]:
            raise ValueError(f"{name} must have shape [num_bs] or [batch, num_bs]")
        return ids

    def _per_ut_ids(self, value, name: str) -> Tensor:
        ids = torch.as_tensor(value, dtype=torch.int64, device=self._device)
        if ids.dim() == 1:
            ids = ids.unsqueeze(0).expand(self.batch_size, -1)
        if ids.shape != self.ut_loc.shape[:2]:
            raise ValueError(f"{name} must have shape [num_ut] or [batch, num_ut]")
        return ids

    def _requested_los_state(self, los) -> Tensor | bool:
        if isinstance(los, bool):
            return los
        if not isinstance(los, Tensor) or los.dtype != torch.bool:
            raise ValueError("los must be True, False, 'random', None or a bool tensor")
        los = los.to(self._device)
        if los.dim() == 2:
            los = los.unsqueeze(0).expand(self.batch_size, -1, -1)
        if los.shape != (self.batch_size, self.num_bs, self.num_ut):
            raise ValueError("a los tensor must have shape [num_bs, num_ut] "
                             "or [batch, num_bs, num_ut]")
        return los

    # ---------------------------------------------------------------- geometry

    @property
    def batch_size(self) -> int:
        return self.ut_loc.shape[0]

    @property
    def num_ut(self) -> int:
        return self.ut_loc.shape[1]

    @property
    def num_bs(self) -> int:
        return self.bs_loc.shape[1]

    @property
    def h_ut(self) -> Tensor:
        """UT heights [m], `[batch, num_ut]`."""
        return self.ut_loc[:, :, 2]

    @property
    def h_bs(self) -> Tensor:
        """BS heights [m], `[batch, num_bs]`."""
        return self.bs_loc[:, :, 2]

    @property
    def distance_2d_out(self) -> Tensor:
        return self.distance_2d - self.distance_2d_in

    @property
    def distance_3d_out(self) -> Tensor:
        return self.distance_3d - self.distance_3d_in

    @property
    def num_clusters_los(self) -> int:
        return self._params.num_clusters()[0]

    @property
    def num_clusters_nlos(self) -> int:
        return self._params.num_clusters()[1]

    @property
    def num_clusters_indoor(self) -> int:
        return self._params.num_clusters()[2]

    @property
    def num_clusters_max(self) -> int:
        return max(self._params.num_clusters())

    def _compute_distances_and_angles(self) -> None:
        """The BS-UT distances, the UT-UT distances and the LoS angles."""
        delta = self.ut_loc.unsqueeze(1) - self.bs_virtual_loc
        self.distance_2d = torch.sqrt((delta[..., :2] ** 2).sum(dim=3))
        self.distance_3d = torch.sqrt((delta**2).sum(dim=3))

        los_aod = torch.atan2(delta[..., 1], delta[..., 0])
        los_zod = torch.atan2(self.distance_2d, delta[..., 2])
        self.los_aod = wrap_angle_0_360(rad_2_deg(los_aod))
        self.los_aoa = wrap_angle_0_360(rad_2_deg(los_aod + math.pi))
        self.los_zod = wrap_angle_0_360(rad_2_deg(los_zod))
        self.los_zoa = wrap_angle_0_360(rad_2_deg(math.pi - los_zod))

        ut_xy = self.ut_loc[..., :2]
        delta_ut = ut_xy.unsqueeze(1) - ut_xy.unsqueeze(2)
        self.matrix_ut_distance_2d = torch.sqrt((delta_ut**2).sum(dim=3))

    def _compute_bs_site_representatives(self) -> None:
        """Group co-sited sectors, so they can share their site-level draws.

        Without explicit ids, base stations at exactly the same position count
        as co-sited; ones that differ by a rounding error stay separate.
        """
        bs_index = torch.arange(self.num_bs, dtype=torch.int64, device=self._device)
        if self._explicit_bs_site_ids:
            ids = self.bs_site_ids
            same_site = ids.unsqueeze(2) == ids.unsqueeze(1)
        else:
            same_site = (self.bs_loc.unsqueeze(2) == self.bs_loc.unsqueeze(1)).all(dim=-1)
        candidates = torch.where(same_site, bs_index.reshape(1, 1, -1),
                                 torch.full_like(same_site, self.num_bs, dtype=torch.int64))
        self.bs_site_representatives = candidates.min(dim=2).values
        if not self._explicit_bs_site_ids:
            self.bs_site_ids = self.bs_site_representatives

    def share_by_bs_site(self, value: Tensor) -> Tensor:
        """Replace each BS's slice of `value` with its site representative's."""
        index = self.bs_site_representatives
        while index.dim() < value.dim():
            index = index.unsqueeze(-1)
        return torch.gather(value, dim=1, index=index.expand(value.shape))

    # ------------------------------------------------------------- link state

    def _rand(self, shape) -> Tensor:
        return torch.rand(shape, dtype=self._dtype, device=self._device,
                          generator=self._generator)

    def _randn(self, shape) -> Tensor:
        return torch.randn(shape, dtype=self._dtype, device=self._device,
                           generator=self._generator)

    def _sample_los(self) -> None:
        """Draw the LoS state of each link (Section 7.4.2)."""
        if isinstance(self._requested_los, Tensor):
            los = self._requested_los
        elif self._requested_los is not None:
            los = torch.full((self.batch_size, self.num_bs, self.num_ut),
                             self._requested_los, dtype=torch.bool, device=self._device)
        elif self.spatial_consistency_enabled:
            los = self._sample_correlated_los()
        else:
            los = self._rand((self.batch_size, self.num_bs, self.num_ut)) < self.los_probability

        los = self.share_by_bs_site(los)
        self.outdoor_los = los
        self.los = los if self.indoor_links_can_be_los else los & ~self.indoor.unsqueeze(1)

    def _sample_correlated_los(self) -> Tensor:
        """Draw the LoS state from a spatially correlated Gaussian copula."""
        uniform = correlated_uniform(
            (self.batch_size, self.num_bs, self.num_ut, 1),
            self.matrix_ut_distance_2d.unsqueeze(1),
            self.los_state_correlation_distance,
            states=self.ut_spatial_region_ids.unsqueeze(1), generator=self._generator,
        )
        return uniform.squeeze(-1) < self.los_probability

    def _sample_indoor_distance(self, distance_2d_in: Tensor | None) -> None:
        """Draw how far an indoor UT sits inside its building (Section 7.4.3.1)."""
        if self.native_indoor:
            # The whole link is inside; there is no outdoor part.
            self.distance_2d_in, self.distance_3d_in = self.distance_2d, self.distance_3d
            return
        if distance_2d_in is not None:
            self._raw_distance_2d_in = self._expand_given_indoor_distance(distance_2d_in)
        elif self._raw_distance_2d_in is None:
            self._raw_distance_2d_in = (
                self._draw_indoor_depth() * (self.max_2d_in - self.min_2d_in)
                + self.min_2d_in
            )

        indoor = self.indoor.unsqueeze(1).to(self._dtype)
        self.distance_2d_in = self._raw_distance_2d_in * indoor
        # The indoor hop keeps the same share of the 3D distance as of the 2D one.
        ratio = self.distance_2d_in / self.distance_2d.clamp_min(torch.finfo(self._dtype).tiny)
        self.distance_3d_in = torch.where(self.distance_2d > 0.0, ratio,
                                           torch.zeros_like(ratio)) * self.distance_3d

    def _expand_given_indoor_distance(self, distance_2d_in: Tensor) -> Tensor:
        value = self._real(distance_2d_in)
        ut_shape = (self.batch_size, self.num_ut)
        link_shape = (self.batch_size, self.num_bs, self.num_ut)
        if value.shape == ut_shape:
            return value.unsqueeze(1).expand(-1, self.num_bs, -1)
        if self._legacy_o2i and value.shape == link_shape:
            return self.share_by_bs_site(value)
        raise ValueError("distance_2d_in must have shape [batch, num_ut]"
                         + (" or [batch, num_bs, num_ut]" if self._legacy_o2i else ""))

    def _draw_indoor_depth(self) -> Tensor:
        """The normalised indoor depth, in `[0, 1]`."""
        if self._legacy_o2i:
            # Table 7.4.3-3: one uniform draw per link, shared within a site.
            return self.share_by_bs_site(
                self._rand((self.batch_size, self.num_bs, self.num_ut))
            )
        if self.spatial_consistency_enabled:
            uniform = correlated_uniform(
                (self.batch_size, self.num_ut, 2), self.matrix_ut_distance_2d,
                self._real(_INDOOR_DEPTH_CORR_DIST), states=self.ut_spatial_region_ids,
                rank_correlation=True, generator=self._generator,
            )
        else:
            uniform = self._rand((self.batch_size, self.num_ut, 2))
        return uniform.min(dim=-1).values.unsqueeze(1).expand(-1, self.num_bs, -1)

    # ---------------------------------------------------- parameters per link

    def get_param(self, name: str) -> Tensor:
        """The Table 7.5-6 parameter `name` of each link, `[batch, num_bs, num_ut]`.

        Each link reads the LoS, NLoS or O2I column according to its state.
        """
        return self.broadcast_params(*self._params.columns(name, self._fc_ghz_lsp))

    def broadcast_params(self, value_los, value_nlos, value_o2i) -> Tensor:
        """Pick one of three values per link, by link state.

        A value is a Python number or a tensor. A number is left as one:
        `torch.where` takes it without promoting the result, and making a
        scalar tensor of it on a GPU would block on a host-to-device copy,
        which this would do per parameter per call.
        """
        indoor = self.indoor.unsqueeze(1)
        out = torch.zeros((self.batch_size, self.num_bs, self.num_ut),
                          dtype=self._dtype, device=self._device)
        los, nlos, o2i = (v if isinstance(v, Real) else self._real(v)
                          for v in (value_los, value_nlos, value_o2i))
        out = torch.where(self.los, los, out)
        mask = ~self.los & ~indoor if self.use_indoor_lsp_params else ~self.los
        out = torch.where(mask, nlos, out)
        if self.use_indoor_lsp_params:
            out = torch.where(indoor, o2i, out)
        return out
