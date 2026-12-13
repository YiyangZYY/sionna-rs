# RT Tutorials

Sionna 2.2.1 RT (Ray Tracing) tutorials migrated to `sionna_rs.rt` (Rust + CUDA SAH BVH + pure PyTorch differentiable EM engine, with zero Mitsuba, Dr.Jit, or native `sionna` runtime dependencies).

All 7 RT tutorials below have been adapted to `sionna_rs.rt` and verified end-to-end on CUDA. Each notebook ends with a self-contained **Benchmark: `sionna_rs.rt` vs. Native `sionna.rt` (Accuracy & Speed)** cell that compares numerical accuracy and wall-clock runtime on identical inputs (automatically skipped if native `sionna.rt` is not installed).

## Tutorials

- [Introduction.ipynb](Introduction.ipynb) — Loading scenes, `PlanarArray`, `PathSolver`, CIR/CFR, and PyTorch autograd through `RadioMaterial`
- [Radio-Maps.ipynb](Radio-Maps.ipynb) — `RadioMapSolver`, `PlanarRadioMap`, `MeshRadioMap`, RSS/SINR/CDF, and `sample_positions()`
- [Mobility.ipynb](Mobility.ipynb) — Moving transmitters/receivers, Doppler shifts, and time-varying OFDM channel responses
- [Scattering.ipynb](Scattering.ipynb) — Diffuse scattering patterns (`LambertianPattern`, `DirectivePattern`, `BackscatteringPattern`) and diffuse path tracing
- [Scene-Edit.ipynb](Scene-Edit.ipynb) — Loading built-in urban scenes (`simple_street_canyon_with_cars`), `Scene.edit(add=..., remove=...)`, moving/cloning `SceneObject`s, and automatic BVH rebuilds
- [RCS.ipynb](RCS.ipynb) — ISAC sensing with `ConstantRCSSensingTarget`, 3GPP TR 38.901 `TR38901SensingTarget`, and `RCSSolver`
- [Diffraction.ipynb](Diffraction.ipynb) — UTD Fresnel transition function `f_utd` and wedge geometry lit/shadow region sweep
