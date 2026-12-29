"""Compare planar propagation modes in a room with an open doorway."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import torch

import sionna_rs.rt as rt


WALLS = [
    ((0., -5.), (0., 1.)), ((0., 2.5), (0., 5.)),
    ((-8., -5.), (8., -5.)), ((-8., 5.), (8., 5.)),
    ((-8., -5.), (-8., 5.)), ((8., -5.), (8., 5.)),
]


def room():
    scene = rt.Scene(frequency=3.5e9)
    wall = rt.RadioMaterial("wall", relative_permittivity=4., conductivity=.08,
                            thickness=.06, scattering_coefficient=.55)
    for i, (a, b) in enumerate(WALLS):
        scene.add(rt.SceneObject(
            f"wall{i}", vertices=[[*a, 0.], [*b, 0.], [*b, 4.], [*a, 4.]],
            faces=[[0, 1, 2], [2, 3, 0]], radio_material=wall,
        ))
    scene.tx_array = rt.PlanarArray(1, 1, polarization="VH")
    scene.set_transmitters([[-4., -1., 3.]], powers_dbm=20.)
    return scene


@torch.no_grad()
def render(path):
    scene = room()
    panels = [
        ("Direct paths", 0, True, False, False, False),
        ("Specular reflection", 1, False, True, False, False),
        ("Through the partition", 1, False, False, True, False),
        ("Diffuse reflection", 1, False, False, False, True),
        ("Combined · up to one hit", 1, True, True, True, True),
        ("Combined · up to two hits", 2, True, True, True, True),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(12, 5.9), layout="constrained", sharex=True, sharey=True)
    for ax, (label, depth, los, specular, through, diffuse) in zip(axes.flat, panels, strict=True):
        result = rt.RadioMapSolver()(
            scene, center=[0., 0., 1.5], size=[16., 10.], cell_size=[.25, .25],
            output="coverage", samples_per_tx=1_048_576, max_depth=depth, seed=42,
            reflection_model="jones", los=los, specular_reflection=specular,
            refraction=through, transmission=through, diffuse_reflection=diffuse,
        )
        result.plot("rss", ax=ax, cmap="magma", vmin=-70, vmax=-25, colorbar=False)
        ax.set_facecolor("#e6ebef")
        for a, b in WALLS:
            ax.plot(*zip(a, b), color="#4cd3cf", lw=1.8)
        ax.scatter(-4., -1., marker="^", s=58, facecolor="white", edgecolor="#143242")
        ax.set(xlim=(-8, 8), ylim=(-5, 5), xticks=[-8, -4, 0, 4, 8], yticks=[-5, 0, 5])
        ax.set_title(label, loc="left", color="#143242", fontsize=12, fontweight="bold")
        ax.label_outer()
    fig.colorbar(axes[0, 0].collections[0], ax=axes, label="Received power [dBm]", shrink=.85)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("dist/examples/propagation.png"))
    render(parser.parse_args().out)
