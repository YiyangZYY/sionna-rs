"""Compare wedge and reflected-wedge RSS with a shared Matplotlib scale."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import torch

import sionna_rs.rt as rt


@torch.no_grad()
def render(path):
    scene = rt.load_scene(rt.scenes.box_knife, merge_shapes=False)
    scene.frequency = 3.5e9
    scene.tx_array = rt.PlanarArray(1, 1, polarization="V")
    scene.set_transmitters([[4., 1., 4.]], powers_dbm=20.)
    solver = rt.RadioMapSolver()
    grid = dict(center=[0., 0., 1.5], size=[10., 10.], cell_size=[.125, .125],
                samples_per_tx=0, max_depth=2, los=False, refraction=False,
                diffraction=True, specular_reflection=True, reflection_model="jones")
    single = solver(scene, **grid).rss[0]
    combined = solver(scene, reflected_diffraction=True, **grid).rss[0]
    panels = [("Diffraction only", single), ("One reflection + diffraction", combined - single),
              ("Total diffracted power", combined)]
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 4.), layout="constrained", sharex=True, sharey=True)
    for ax, (title, watts) in zip(axes, panels, strict=True):
        dbm = 10 * torch.log10(watts) + 30
        image = ax.imshow(dbm.cpu(), origin="lower", extent=(-5, 5, -5, 5), interpolation="nearest",
                          cmap="magma", vmin=-90, vmax=-40)
        ax.set_facecolor("#e6ebef")
        ax.scatter(4., 1., marker="^", s=52, facecolor="white", edgecolor="#143242")
        ax.set(xlabel="x [m]", xticks=[-4, -2, 0, 2, 4], yticks=[-4, -2, 0, 2, 4])
        ax.set_title(title, loc="left", color="#143242", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("y [m]")
    fig.colorbar(image, ax=axes, label="Received power [dBm]", shrink=.86, extend="both")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=135)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("dist/examples/reflected-diffraction-maps.png"))
    render(parser.parse_args().out)
