"""Plot the two reflection and diffraction orders from a solved channel."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import torch

import sionna_rs.rt as rt
from sionna_rs.rt.constants import InteractionType


def example():
    scene = rt.load_scene(rt.scenes.simple_wedge)
    scene.add(rt.SceneObject(
        "panel", vertices=[[-5., 0., 0.], [-5., 3., 0.], [-5., 3., 6.], [-5., 0., 6.]],
        faces=[[0, 1, 2], [0, 2, 3]],
        radio_material=rt.RadioMaterial("slab", thickness=.04, relative_permittivity=5.),
    ))
    scene.tx_array = scene.rx_array = rt.PlanarArray(1, 1, pattern="iso", polarization="VH")
    scene.add(rt.Transmitter("tx", [3., 4., 2.]))
    scene.add(rt.Receiver("rx", [4., 3., 4.]))
    return scene


@torch.no_grad()
def render(path):
    scene = example()
    paths = rt.PathSolver()(scene, max_depth=2, samples_per_src=4096, los=False, refraction=False,
                            diffraction=True, specular_reflection=True, reflected_diffraction=True)
    spec, diff = InteractionType.SPECULAR, InteractionType.DIFFRACTION
    first, second = paths.interactions[0, 0]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 3.8), layout="constrained", sharey=True)
    for ax, (a, b, label) in zip(axes, [(spec, diff, "Reflection → diffraction"),
                                        (diff, spec, "Diffraction → reflection")], strict=True):
        slot = (paths.valid[0, 0] & (first == a) & (second == b)).nonzero().item()
        vertices = paths.vertices[0, 0, :, slot]
        xy = torch.vstack([scene.get("tx").position, vertices, scene.get("rx").position])[:, :2]
        delay = paths.tau[0, 0, slot] * 1e9
        ax.set_title(label, loc="left", fontweight="bold", color="#143242")
        ax.set_title(f"{delay:.2f} ns", loc="right", color="#126c70")
        ax.set_aspect("equal")
        ax.set(xlim=(-6.3, 5.3), ylim=(-1.2, 5.), xlabel="X [m]")
        ax.set_facecolor("#f7f9fa")
        ax.grid(color="#dde5ea", linewidth=.7)
        ax.set_axisbelow(True)
        ax.plot([-5, -5], [0, 3], color="#475f73", linewidth=4)
        ax.fill_between([0, 6], -2, 0, color="#dae3ea")
        ax.plot([0, 0, 6], [-2, 0, 0], color="#475f73", linewidth=3)
        ax.plot(*xy.T, color="#126c70", linewidth=2)
        for start, end in zip(xy, xy[1:]):
            ax.annotate("", xy=start.lerp(end, .62), xytext=start.lerp(end, .43),
                        arrowprops=dict(arrowstyle="-|>", color="#126c70", lw=2, mutation_scale=14))
        for event, pos in zip((a, b), xy[1:3], strict=True):
            marker, color = ("s", "#ce661a") if event == spec else ("D", "#8a4599")
            ax.scatter(*pos, s=70, marker=marker, color=color, edgecolor="white", zorder=4)
        for pos, name in [(xy[0], "TX"), (xy[-1], "RX")]:
            ax.scatter(*pos, s=65, color="#143242", edgecolor="white", zorder=4)
            ax.annotate(name, pos, (8, 5), textcoords="offset points", fontweight="bold", color="#143242")
        for spine in ax.spines.values():
            spine.set_color("#c1cfd8")
    axes[0].set_ylabel("Y [m]")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("dist/examples/reflected_diffraction.png"))
    render(parser.parse_args().out)
