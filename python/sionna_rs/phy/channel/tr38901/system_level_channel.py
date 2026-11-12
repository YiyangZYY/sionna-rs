"""The TR 38.901 system-level channel: Steps 1 to 12 of Section 7.5 in order.

Follows `SystemLevelChannel` in Sionna 2.2.1's
`sionna/phy/channel/tr38901/system_level_channel.py` (kind a, plain PyTorch).
It owns no maths of its own. It composes the scenario (geometry and link
state), `LSPGenerator` (Steps 1 to 4), `RaysGenerator` (Steps 5 to 9) and
`ChannelCoefficientsGenerator` (Steps 10 and 11), then applies path loss and
shadow fading (Step 12).

The generators work in the downlink view, `[batch, num_bs, num_ut, ...]`. For
the uplink the UT transmits, so every per-link quantity is transposed and the
arrival and departure angles swap before Step 11.

Differences from Sionna:
- it is called like this project's `CDL` and `TDL`,
  `(batch_size, num_time_steps, sampling_frequency)`, so
  `GenerateOFDMChannel` and `GenerateTimeChannel` can drive it. The batch size
  is the topology's.
- spatial consistency is the scenario's `spatial_consistency` argument, and
  blockage a model object, `blockage=BlockageModelA("portrait")`, instead of
  Sionna's `enable_blockage` and `blockage_*` arguments.
- no `show_topology` (plotting stays out of the engine), and no
  pre-allocated topology buffers (CUDA-graph capture lives in `links/`).
"""

from dataclasses import replace

import torch
from torch import Tensor

from sionna_rs.phy.channel.channel_model import ChannelModel
from sionna_rs.phy.channel.tr38901.channel_coefficients import (
    ChannelCoefficientsGenerator,
    Rays,
    Topology,
)
from sionna_rs.phy.channel.tr38901.lsp import LSP, LSPGenerator
from sionna_rs.phy.channel.tr38901.rays import RaysGenerator
from sionna_rs.phy.channel.utils import deg_2_rad

__all__ = ["SystemLevelChannel"]


def _swap_bs_ut(x: Tensor) -> Tensor:
    """`[batch, num_bs, num_ut, ...]` -> `[batch, num_ut, num_bs, ...]`."""
    return x.transpose(1, 2)


class SystemLevelChannel(ChannelModel):
    """Channel impulse responses of a TR 38.901 system-level scenario.

    :param scenario: a `UMaScenario`, `UMiScenario` or `RMaScenario`.
    :param always_generate_lsp: draw fresh LSPs on every call. Otherwise one
        LSP realisation is drawn per topology and reused until it changes.
    :param blockage: a `BlockageModelA` or `BlockageModelB` (Section 7.6.4), or
        `None` for no blockage.

    Call `set_topology` first. A call returns `(a, tau)`, plus the rays in the
    TX/RX view when `return_rays` is set:
    - `a`: `[batch, num_rx, num_rx_ant, num_tx, num_tx_ant, num_paths, num_time_steps]`,
      complex path coefficients;
    - `tau`: `[batch, num_rx, num_tx, num_paths]`, path delays [s].
    """

    def __init__(self, scenario, always_generate_lsp: bool = False, blockage=None):
        super().__init__()
        self.scenario = scenario
        self.always_generate_lsp = bool(always_generate_lsp)
        self.return_rays = False
        self._lsp_generator = LSPGenerator(scenario)
        self._rays_generator = RaysGenerator(scenario, blockage=blockage)
        if scenario.direction == "uplink":
            tx_array, rx_array = scenario.ut_array, scenario.bs_array
        else:
            tx_array, rx_array = scenario.bs_array, scenario.ut_array
        self._coefficients = ChannelCoefficientsGenerator(
            scenario.carrier_frequency, tx_array, rx_array, subclustering=True,
            dtype=scenario._dtype, device=scenario._device, generator=scenario._generator,
        )
        self._lsp = None
        self._has_topology = False

    def set_topology(self, *args, **kwargs) -> None:
        """Set the network geometry; takes the scenario's `set_topology` arguments.

        Unchanged arguments may be left out, as in the scenario. A new topology
        draws a new LSP realisation.
        """
        if self.scenario.set_topology(*args, **kwargs):
            self._lsp_generator.topology_updated()
            self._rays_generator.topology_updated()
            if not self.always_generate_lsp:
                self._lsp = self._lsp_generator()
        self._has_topology = True

    def sample_lsp(self) -> LSP:
        """A fresh LSP realisation for the current topology, not kept."""
        if not self._has_topology:
            raise RuntimeError("set_topology must be called before sample_lsp")
        return self._lsp_generator()

    def forward(self, batch_size: int | None, num_time_steps: int,
                sampling_frequency: float):
        if not self._has_topology:
            raise RuntimeError("set_topology must be called before generating channels")
        if batch_size is not None and batch_size != self.scenario.batch_size:
            raise ValueError(f"batch_size {batch_size} differs from the topology's "
                             f"{self.scenario.batch_size}")
        lsp = self._lsp_generator() if self.always_generate_lsp else self._lsp
        rays = self._rays_generator(lsp)
        a, tau, rays = self._channel(lsp, rays, num_time_steps, sampling_frequency)
        return (a, tau, rays) if self.return_rays else (a, tau)

    def _channel(self, lsp: LSP, rays: Rays, num_time_steps: int,
                 sampling_frequency: float) -> tuple[Tensor, Tensor, Rays]:
        """Steps 10 to 12 for given LSPs and rays (in the downlink view)."""
        s = self.scenario
        topology = Topology(
            velocities=s.ut_velocities,
            moving_end="rx" if s.direction == "downlink" else "tx",
            los_aoa=deg_2_rad(s.los_aoa), los_aod=deg_2_rad(s.los_aod),
            los_zoa=deg_2_rad(s.los_zoa), los_zod=deg_2_rad(s.los_zod),
            los=s.los, distance_3d=s.distance_3d,
            tx_orientations=s.bs_orientations if s.direction == "downlink" else s.ut_orientations,
            rx_orientations=s.ut_orientations if s.direction == "downlink" else s.bs_orientations,
        )
        c_ds = s.get_param("cDS") * 1e-9  # The tables give the cluster delay spread in ns.
        k_factor, sf = lsp.k_factor, lsp.sf
        pathloss = lsp.pathloss

        if s.direction == "uplink":
            # The UT transmits: what arrived at the UT now departs from it.
            optional = lambda x: None if x is None else _swap_bs_ut(x)  # noqa: E731
            rays = replace(
                rays,
                delays=_swap_bs_ut(rays.delays), powers=_swap_bs_ut(rays.powers),
                aoa=_swap_bs_ut(rays.aod), aod=_swap_bs_ut(rays.aoa),
                zoa=_swap_bs_ut(rays.zod), zod=_swap_bs_ut(rays.zoa),
                xpr=_swap_bs_ut(rays.xpr), phases=optional(rays.phases),
                strongest_clusters=optional(rays.strongest_clusters),
                blockage_loss_db=optional(rays.blockage_loss_db),
                los_blockage_loss_db=optional(rays.los_blockage_loss_db),
            )
            topology = replace(
                topology,
                los_aoa=_swap_bs_ut(topology.los_aod), los_aod=_swap_bs_ut(topology.los_aoa),
                los_zoa=_swap_bs_ut(topology.los_zod), los_zod=_swap_bs_ut(topology.los_zoa),
                los=_swap_bs_ut(topology.los), distance_3d=_swap_bs_ut(topology.distance_3d),
            )
            c_ds, k_factor, sf = _swap_bs_ut(c_ds), _swap_bs_ut(k_factor), _swap_bs_ut(sf)
            pathloss = None if pathloss is None else _swap_bs_ut(pathloss)

        # h: [batch, num_tx, num_rx, num_paths, num_rx_ant, num_tx_ant, num_time_steps]
        h, delays = self._coefficients(num_time_steps, sampling_frequency, k_factor,
                                       rays, topology, c_ds)
        h = h * self._step_12_gain(sf, pathloss).to(h.dtype).reshape(*sf.shape, 1, 1, 1, 1)

        a = h.permute(0, 2, 4, 1, 5, 3, 6).detach()
        tau = delays.permute(0, 2, 1, 3).detach()
        return a, tau, rays

    def _step_12_gain(self, sf: Tensor, pathloss: Tensor | None) -> Tensor:
        """Step 12: the amplitude gain of path loss [dB] and shadow fading."""
        s = self.scenario
        if s.pathloss_enabled and pathloss is None:
            raise RuntimeError("the path loss was not drawn with the LSPs")
        pl_db = pathloss if s.pathloss_enabled else torch.zeros_like(sf)
        if not s.shadow_fading_enabled:
            sf = torch.ones_like(sf)
        return torch.pow(10.0, -pl_db / 20.0) * torch.sqrt(sf)

    def show_topology(self, bs_index: int = 0, batch_index: int = 0):
        """Plot the 3D BS/UT topology for `batch_index`, colouring UTs by
        indoor/outdoor and LoS/NLoS state with respect to `bs_index`."""
        import matplotlib.pyplot as plt

        s = self.scenario
        ut_loc = s.ut_loc[batch_index].detach().cpu().numpy()
        bs_loc = s.bs_loc[batch_index].detach().cpu().numpy()
        indoor = s.indoor[batch_index].detach().cpu().numpy().astype(bool)
        los = s.los[batch_index, bs_index].detach().cpu().numpy().astype(bool)

        fig = plt.figure()
        ax = fig.add_subplot(111, projection="3d")
        ax.scatter(bs_loc[:, 0], bs_loc[:, 1], bs_loc[:, 2], c="k", marker="^", s=60, label="BS")
        for mask, color, label in [
            ((~indoor) & los, "g", "UT Outdoor LoS"),
            ((~indoor) & (~los), "r", "UT Outdoor NLoS"),
            (indoor & los, "b", "UT Indoor LoS"),
            (indoor & (~los), "m", "UT Indoor NLoS"),
        ]:
            if mask.any():
                ax.scatter(ut_loc[mask, 0], ut_loc[mask, 1], ut_loc[mask, 2],
                           c=color, marker="o", label=label)
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.set_zlabel("z (m)")
        ax.set_title(f"Network Topology (batch {batch_index}, BS {bs_index})")
        ax.legend()
        return fig
