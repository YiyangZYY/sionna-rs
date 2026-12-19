"""RT PathSolver + CFR in Sionna RT 2.2.1 and in sionna-rs, on the same GPU.

Times ray-traced path finding (`PathSolver`) at 100k and 500k rays plus OFDM
channel frequency response (`paths.cfr`) on `simple_street_canyon`.

    python bench/rt/path_solver.py
"""

from __future__ import annotations

import time

import torch

from sionna_rs.phy.channel import subcarrier_frequencies as rs_subcarrier_frequencies
import sionna_rs.rt as rs_rt

try:
    import drjit as dr
    from sionna.phy.channel import subcarrier_frequencies as nv_subcarrier_frequencies
    import sionna.rt as nv_rt

    HAS_SIONNA = True
except ImportError:
    dr = None
    nv_subcarrier_frequencies = None
    nv_rt = None
    HAS_SIONNA = False


def time_ms(fn, reps: int, warmup: int = 3, *, sync_drjit: bool = False) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    if sync_drjit and dr is not None:
        dr.sync_thread()
    start = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    if sync_drjit and dr is not None:
        dr.sync_thread()
    return (time.perf_counter() - start) / reps * 1e3


def build_rs_scene(dev: torch.device):
    scene = rs_rt.load_scene(rs_rt.scenes.simple_street_canyon, device=dev)
    scene.tx_array = rs_rt.PlanarArray(
        num_rows=1, num_cols=1, pattern="iso", polarization="V", device=dev
    )
    scene.rx_array = rs_rt.PlanarArray(
        num_rows=1, num_cols=1, pattern="iso", polarization="V", device=dev
    )
    scene.add(rs_rt.Transmitter("tx", position=[-33.0, 11.0, 32.0], device=dev))
    scene.add(rs_rt.Receiver("rx", position=[28.0, -11.0, 1.5], device=dev))
    _ = scene.bvh  # pre-build BVH outside solver timing
    return scene


def build_nv_scene():
    scene = nv_rt.load_scene(nv_rt.scene.simple_street_canyon)
    scene.tx_array = nv_rt.PlanarArray(
        num_rows=1, num_cols=1, pattern="iso", polarization="V"
    )
    scene.rx_array = nv_rt.PlanarArray(
        num_rows=1, num_cols=1, pattern="iso", polarization="V"
    )
    scene.add(nv_rt.Transmitter("tx", position=[-33.0, 11.0, 32.0]))
    scene.add(nv_rt.Receiver("rx", position=[28.0, -11.0, 1.5]))
    return scene


def run_case(name: str, ours_fn, theirs_fn, reps: int) -> None:
    ours = time_ms(ours_fn, reps)
    if theirs_fn is not None:
        theirs = time_ms(theirs_fn, reps, sync_drjit=True)
        print(f"{name:<38}{theirs:>12.2f}{ours:>14.2f}{theirs / ours:>9.2f}x")
    else:
        print(f"{name:<38}{'n/a':>12}{ours:>14.2f}{'n/a':>10}")


def main() -> None:
    dev = torch.device("cuda:0")
    print(f"{torch.cuda.get_device_name(dev)}, torch {torch.__version__}\n")
    print(f"{'case':<38}{'Sionna ms':>12}{'sionna-rs ms':>14}{'speed-up':>10}")

    rs_scene = build_rs_scene(dev)
    rs_solver = rs_rt.PathSolver()

    nv_scene = build_nv_scene() if HAS_SIONNA else None
    nv_solver = nv_rt.PathSolver() if HAS_SIONNA else None

    def _nv_solve(n: int):
        p = nv_solver(
            nv_scene,
            max_depth=3,
            samples_per_src=n,
            specular_reflection=True,
            diffuse_reflection=False,
            refraction=False,
        )
        dr.eval(p.a, p.tau)
        return p

    for n_samples in (100_000, 500_000):
        run_case(
            f"PathSolver ({n_samples // 1000}k rays, depth=3)",
            lambda n=n_samples: rs_solver(
                rs_scene,
                max_depth=3,
                samples_per_src=n,
                specular_reflection=True,
                diffuse_reflection=False,
                refraction=False,
            ),
            (lambda n=n_samples: _nv_solve(n)) if nv_solver else None,
            reps=10,
        )

    rs_paths = rs_solver(
        rs_scene,
        max_depth=3,
        samples_per_src=100_000,
        specular_reflection=True,
        diffuse_reflection=False,
        refraction=False,
    )
    nv_paths = (
        nv_solver(
            nv_scene,
            max_depth=3,
            samples_per_src=100_000,
            specular_reflection=True,
            diffuse_reflection=False,
            refraction=False,
        )
        if nv_solver
        else None
    )
    freqs_rs = rs_subcarrier_frequencies(1024, 30e3, device=dev)
    freqs_nv = freqs_rs.cpu().numpy() if HAS_SIONNA else None
    run_case(
        "Paths.cfr (1024 subcarriers)",
        lambda: rs_paths.cfr(frequencies=freqs_rs, normalize=True, out_type="torch"),
        (lambda: nv_paths.cfr(frequencies=freqs_nv, normalize=True, out_type="numpy"))
        if nv_paths is not None
        else None,
        reps=50,
    )


if __name__ == "__main__":
    main()
