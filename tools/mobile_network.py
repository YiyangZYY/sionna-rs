"""Plot two moving users on a dual-polarized street map with the plot extra."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import torch

import sionna_rs.rt as rt
from sionna_rs.rt.visualization.geometry import tx_colors
from sionna_rs.sys import simulate_mobility


@torch.no_grad()
def main():
    scene = rt.load_scene(rt.scenes.simple_street_canyon)
    scene.frequency, scene.bandwidth = 3.5e9, 20e6
    scene.tx_array = rt.PlanarArray(1, 1, polarization="VH")
    scene.set_transmitters([[-42., -2., 10.], [42., -2., 10.]],
                           names=["West", "East"], powers_dbm=30.)
    grid = rt.RadioMapSolver()(
        scene, center=[0., 0., 1.5], size=[152., 88.], cell_size=[2., 2.],
        precoding_vec=torch.tensor([1., 1j]) / 2**.5, reflection_model="jones",
        max_depth=2, refraction=False, samples_per_tx=65_536,
    )

    # The users move in opposite directions at 5 m/s, sampled every 0.2 s.
    x = torch.arange(-65., 66.)
    seconds = torch.arange(len(x)) * .2
    tracks = torch.empty(len(x), 2, 3)
    tracks[:, :, 0] = torch.stack((x, -x), 1)
    tracks[:, :, 1] = torch.tensor([4., -5.])
    tracks[:, :, 2] = 1.5
    links = rt.trajectory_rss(grid, tracks)
    demand = torch.full_like(links[..., 0], 30e6)
    demand[40:80, 1] = 5e6
    result = simulate_mobility(
        links, noise_power_w=grid.thermal_noise_power, bandwidth_hz=scene.bandwidth,
        hysteresis_db=3., trigger_steps=3, demand_bps=demand,
    )
    events = result.handover[:, 0]
    print("Eastbound handovers (s)", seconds[events].tolist())
    print("Handovers per user", result.handover.sum(0).tolist())

    colors = tx_colors(grid.num_tx) / 255
    ink = "#162c43"
    fig = plt.figure(figsize=(12, 5.6), layout="constrained")
    spec = fig.add_gridspec(2, 2, width_ratios=(1.35, 1))
    plan = fig.add_subplot(spec[:, 0])
    power = fig.add_subplot(spec[0, 1])
    load = fig.add_subplot(spec[1, 1], sharex=power)
    scene.preview(plan, radio_map=grid, metric="association", colorbar=False)
    plan.set_title("Strongest site and eastbound route", loc="left", color=ink)
    plan.plot(x, tracks[:, 0, 1], color=ink, lw=1.6)
    plan.plot(x[-1], tracks[-1, 0, 1], ">", color=ink)
    plan.scatter(*tracks[events, 0, :2].T, marker="D", s=54, color="white", edgecolor=ink,
                 label="Eastbound handover", zorder=5)
    plan.legend(loc="lower left", framealpha=.95, ncol=2)
    power.set_title("Eastbound received power", loc="left", color=ink)
    load.set_title("Airtime used by both users", loc="left", color=ink)
    for i, name in enumerate(grid.tx_names):
        power.plot(seconds, 10 * links[:, 0, i].log10() + 30, color=colors[i], label=name)
        load.step(seconds, result.load[:, i], where="post", color=colors[i], label=name)
    for t in seconds[events]:
        power.axvline(float(t), color=ink, ls="--", lw=1., label="Handover")
    power.set_ylabel("RSS [dBm]")
    power.legend(frameon=False, fontsize=9, ncol=3, loc="lower center")
    power.margins(y=.22)
    load.set_ylim(-.03, 1.05)
    load.yaxis.set_major_formatter(PercentFormatter(1.))
    load.set_xlabel("Time [s]")
    for ax in (plan, power, load):
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=ink)
        ax.set_axisbelow(True)
    for ax in (power, load):
        ax.set_xlim(0, float(seconds[-1]))
        ax.grid(axis="y", color="#dce3eb")
    fig.suptitle("Two users crossing a street canyon     /     3.5 GHz     /     20 MHz",
                 fontsize=15, fontweight="bold", color=ink)
    out = Path("dist/examples/mobility.png")
    out.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(out)


if __name__ == "__main__":
    main()
