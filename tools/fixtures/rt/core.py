"""Generate Sionna RT 2.2.1 deterministic golden test vectors for `sionna_rs.rt`.

Writes `fixtures/rt/core.npz` covering:
- ITU material constitutive parameters (`concrete`, `glass`, `metal` at 3.5 & 28 GHz)
- Antenna pattern complex fields (`iso`, `dipole`, `hw_dipole`, `tr38901`)
- Deterministic `PathSolver` paths (`simple_street_canyon`, LoS + specular depth=2)

    python tools/fixtures/rt/core.py
"""

from __future__ import annotations

from pathlib import Path

import drjit as dr
import mitsuba as mi
import numpy as np
import sionna
import sionna.rt as nv_rt

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "fixtures" / "rt" / "core.npz"


def main() -> None:
    data: dict[str, np.ndarray] = {"sionna_version": np.array(sionna.__version__)}

    # 1. ITU material parameters (concrete, glass, metal at 3.5 GHz & 28 GHz)
    mat_names = ["concrete", "glass", "metal"]
    freqs = np.array([3.5e9, 28.0e9], dtype=np.float64)
    eps_r = np.zeros((len(mat_names), len(freqs)), dtype=np.float32)
    sigma = np.zeros((len(mat_names), len(freqs)), dtype=np.float32)
    scene_tmp = nv_rt.load_scene()
    for i, mname in enumerate(mat_names):
        mat = nv_rt.ITURadioMaterial(f"mat_{mname}", mname, thickness=0.1)
        for j, freq in enumerate(freqs):
            scene_tmp.frequency = float(freq)
            mat.scene = scene_tmp
            eps_r[i, j] = float(np.asarray(mat.relative_permittivity).reshape(-1)[0])
            sigma[i, j] = float(np.asarray(mat.conductivity).reshape(-1)[0])
    data["mat_names"] = np.array(mat_names)
    data["mat_freqs"] = freqs.astype(np.float32)
    data["mat_eps_r"] = eps_r
    data["mat_sigma"] = sigma

    # 2. Antenna patterns on a deterministic (theta, phi) grid
    theta = np.linspace(0.15, np.pi - 0.15, 13, dtype=np.float32)
    phi = np.linspace(-np.pi + 0.1, np.pi - 0.1, 13, dtype=np.float32)
    tt, pp = np.meshgrid(theta, phi, indexing="ij")
    th_flat = tt.reshape(-1)
    ph_flat = pp.reshape(-1)
    data["pat_theta"] = th_flat
    data["pat_phi"] = ph_flat

    pat_factories = {
        "iso": nv_rt.antenna_pattern.v_iso_pattern,
        "dipole": nv_rt.antenna_pattern.v_dipole_pattern,
        "hw_dipole": nv_rt.antenna_pattern.v_hw_dipole_pattern,
        "tr38901": nv_rt.antenna_pattern.v_tr38901_pattern,
    }
    th_mi = mi.Float(th_flat)
    ph_mi = mi.Float(ph_flat)
    for name, fn in pat_factories.items():
        c_th, c_ph = fn(th_mi, ph_mi)
        c_th_np = np.asarray(dr.real(c_th), dtype=np.float32) + 1j * np.asarray(
            dr.imag(c_th), dtype=np.float32
        )
        c_ph_np = np.asarray(dr.real(c_ph), dtype=np.float32) + 1j * np.asarray(
            dr.imag(c_ph), dtype=np.float32
        )
        data[f"pat_{name}_theta"] = c_th_np.astype(np.complex64)
        data[f"pat_{name}_phi"] = c_ph_np.astype(np.complex64)

    # 3. Deterministic PathSolver on simple_street_canyon (LoS + specular depth=2)
    scene = nv_rt.load_scene(nv_rt.scene.simple_street_canyon)
    scene.tx_array = nv_rt.PlanarArray(
        num_rows=1, num_cols=1, pattern="iso", polarization="V"
    )
    scene.rx_array = nv_rt.PlanarArray(
        num_rows=1, num_cols=1, pattern="iso", polarization="V"
    )
    tx_pos = np.array([-33.0, 11.0, 32.0], dtype=np.float32)
    rx_pos = np.array([28.0, -11.0, 1.5], dtype=np.float32)
    scene.add(nv_rt.Transmitter("tx", position=tx_pos.tolist()))
    scene.add(nv_rt.Receiver("rx", position=rx_pos.tolist()))

    solver = nv_rt.PathSolver()
    paths = solver(
        scene,
        max_depth=2,
        samples_per_src=200_000,
        los=True,
        specular_reflection=True,
        diffuse_reflection=False,
        refraction=False,
    )
    a_re, a_im = paths.a
    a = (np.asarray(a_re) + 1j * np.asarray(a_im)).reshape(-1)
    tau = np.asarray(paths.tau).reshape(-1)
    valid = np.asarray(paths.valid).reshape(-1).astype(bool)
    a_v = a[valid]
    tau_v = tau[valid]
    order = np.argsort(tau_v)
    data["canyon_tx"] = tx_pos
    data["canyon_rx"] = rx_pos
    data["canyon_tau"] = tau_v[order].astype(np.float32)
    data["canyon_amp"] = np.abs(a_v[order]).astype(np.float32)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, **data)
    print(f"Wrote {OUT} ({OUT.stat().st_size / 1024:.1f} KB, {len(tau_v)} canyon paths)")


if __name__ == "__main__":
    main()
