"""Export a four-site street canyon and sparse handover candidates for Rerun.

Run python tools/multi_tx_scene.py with the viz extra. The chart additionally
requires matplotlib. The 3 dB rule illustrates comparable received powers,
without applying any mobility, hysteresis or time-to-trigger model.
"""

from pathlib import Path

import torch

import sionna_rs.rt as rt
from sionna_rs.rt.visualization import save_rrd
from sionna_rs.rt.visualization.geometry import tx_colors


def plot_coverage(radio_map, output):
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    colors = tx_colors(radio_map.num_tx) / 255
    reduced = radio_map.with_tx_powers_dbm({"East": 20.})
    changed = (radio_map.cell_ind != reduced.cell_ind).sum().item()
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4), facecolor="#f7f7f3")
    fig.subplots_adjust(left=.06, right=.98, top=.77, bottom=.20, wspace=.14)
    fig.text(.06, .91, "Which transmitter serves each street?", fontsize=19,
             weight="bold", color="#11243a")
    fig.text(.06, .85, f"3.5 GHz   /   Direct paths   /   Receiver height 1.5 m   /   "
             f"{changed:,} cells switch serving site after a 10 dB cut at East", color="#445365")
    cmap = ListedColormap(colors)
    cmap.set_bad("#dadddf")
    for ax, m, title in zip(axes, (radio_map, reduced), ("All sites at 30 dBm", "East at 20 dBm"), strict=True):
        values = m.cell_ind.float().masked_fill(m.cell_ind < 0, torch.nan)
        ax.imshow(values.numpy(), origin="lower", cmap=cmap, interpolation="nearest",
                  extent=(-80, 80, -50, 50), vmin=-.5, vmax=m.num_tx-.5)
        ax.scatter(*m.tx_positions[:, :2].numpy().T, s=50, color="#11243a", edgecolors="white")
        ax.set_title(title, fontsize=12, loc="left", color="#11243a", pad=8)
        ax.set_xlabel("East–west distance (m)")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, labelsize=8, colors="#445365")
    axes[0].set_ylabel("North–south distance (m)")
    labels = [Patch(color=c, label=n) for c, n in zip(colors, radio_map.tx_names, strict=True)]
    labels.append(Patch(color="#dadddf", label="No direct path"))
    fig.legend(handles=labels, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(.5, .025))
    fig.savefig(output, dpi=150)
    plt.close(fig)


@torch.no_grad()
def main():
    out = Path("dist/examples")
    out.mkdir(exist_ok=True, parents=True)
    scene = rt.load_scene(rt.scenes.simple_street_canyon)
    scene.frequency = 3.5e9
    scene.tx_array = scene.rx_array = rt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
    sites = {"West": [-53, 0, 12], "East": [53, 0, 12], "North": [-23, 29, 10], "South": [24, -29, 10]}
    for name, position in sites.items():
        scene.add(rt.Transmitter(name, position=position, power_dbm=30.))
    scene.add(rt.Receiver("Mobile", position=[3., 0., 1.5]))
    solver = rt.RadioMapSolver()

    def plane(height, spacing):
        return solver(scene, center=[0., 0., height], size=[160., 100.],
                      cell_size=[spacing, spacing], max_depth=0, tx_batch_size=2)

    coverage = plane(1.5, 0.5)
    # Sample each height separately and keep just the cells of interest.
    boxes = []
    for z in range(3, 12, 2):
        layer = plane(z, 2.)
        first, second = layer.rss.topk(2, dim=0).values
        near_tie = (second > 0) & (first <= 10**0.3 * second)
        boxes.append(layer.cell_centers[near_tie])
    centers = torch.cat(boxes)
    paths = rt.PathSolver()(scene, max_depth=1, samples_per_src=4096, refraction=False)
    save_rrd(scene, out / "street.rrd", radio_map=coverage, paths=paths,
             voxel_centers=centers, voxel_size=2.)
    save_rrd(scene, out / "east-rss.rrd", radio_map=coverage, metric="rss",
             tx="East", value_range=(-60., -25.))
    save_rrd(scene, out / "best-sinr.rrd", radio_map=coverage, metric="sinr",
             value_range=(0., 30.))
    plot_coverage(coverage, out / "street.png")
    print(f"{len(centers)} voxels, {paths.valid.sum().item()} paths, files in {out}")


if __name__ == "__main__":
    main()
