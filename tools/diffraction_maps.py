"""Plot the single-wedge shadow with the public Network and Matplotlib APIs."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import torch

import sionna_rs.rt as rt


@torch.no_grad()
def render(path):
    net = rt.Network.from_scene(rt.scenes.simple_wedge)
    net.scene.frequency = 3.5e9
    net.scene.tx_array = rt.PlanarArray(1, 1, polarization="V")
    net.add_sites([[-10., -10., 2.]], power_dbm=20.)
    panels = [("Direct", True, False), ("Single-wedge diffraction", False, True),
              ("Combined power", True, True)]
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.9), layout="constrained", sharex=True, sharey=True)
    for ax, (title, direct, diffraction) in zip(axes, panels, strict=True):
        result = net.coverage(
            center=[0., 0., 1.5], size=[30., 30.], cell_size=[.125, .125],
            max_depth=1, los=direct, diffraction=diffraction,
            specular_reflection=False, refraction=False,
        )
        result.plot("rss", ax=ax, cmap="magma", vmin=-105, vmax=-35, colorbar=False)
        ax.set_facecolor("#e6ebef")
        ax.plot([0., 0., 15.], [-15., 0., 0.], color="#4cd3cf", lw=2)
        ax.scatter(-10., -10., marker="^", s=52, facecolor="white", edgecolor="#143242")
        ax.set(xlim=(-15, 15), ylim=(-15, 15), xticks=[-10, 0, 10], yticks=[-10, 0, 10])
        ax.set_title(title, loc="left", color="#143242", fontsize=12, fontweight="bold")
        ax.label_outer()
    fig.colorbar(axes[0].collections[0], ax=axes, label="Received power [dBm]", shrink=.86)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=135)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("dist/examples/diffraction.png"))
    render(parser.parse_args().out)
