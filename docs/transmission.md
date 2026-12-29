# Map power through thin walls

Use `transmission=True` to estimate the power that reaches a planar grid through one or more sheets of material. The example below replaces a metal reflector at z = 0 with an 18 mm dielectric sheet. The transmitter is above the sheet, and the measurement plane is below it.

```python
import sionna_rs.rt as rt

scene = rt.load_scene(rt.scenes.simple_reflector)
scene.frequency = 3.5e9
scene.get("reflector").radio_material = rt.RadioMaterial(
    "dielectric", thickness=.018, relative_permittivity=4., conductivity=.08,
)
scene.tx_array = rt.PlanarArray(1, 2, pattern="iso", polarization="VH")
scene.add(rt.Transmitter("tx", position=[-.4, 0., .3], orientation=[.3, .4, .6]))

result = rt.RadioMapSolver()(
    scene, center=[.4, 0., -.3], size=[.4, .4], cell_size=[.2, .2],
    samples_per_tx=32_768, max_depth=1, los=False,
    transmission=True, refraction=True, specular_reflection=False,
)
assert result.path_gain.shape == (1, 2, 2)
assert result.path_gain.min() > 0
```

## Select the paths

- Set `max_depth` to the maximum number of sheets a ray may cross. A cell behind two sheets receives no transmitted power at depth one.
- Use `los=False` to isolate transmitted power. With `los=True` the solver also adds unobstructed direct paths at cell centers. An intervening sheet blocks that direct term.
- Keep `refraction=True` and `specular_reflection=False`. The separate `transmission` flag defaults to false, preserving existing calls. Setting `refraction=True` alone still leaves transmission disabled. Mixed reflection and transmission paths, diffuse scattering and mesh measurement surfaces are unsupported in this mode.

## Interpret the result

Following Sionna RT 2.2.1, each surface represents an entire slab. Its Jones matrix accounts for incidence angle, polarization, conductivity, permittivity, thickness and internal reflections using ITU-R P.2040. The outgoing ray continues in the incident direction. Model each wall as a single sheet. A solid mesh with separate front and back faces counts as two slabs. Keep successive intersections and the measurement plane more than 1 mm apart along a ray to clear the self-intersection tolerance.

[Per-site beams](multi-tx.md#beams-interference-and-limits) combine fields coherently at launch. The solver always uses Jones transport for transmission, independent of `reflection_model`. Each ray contributes power when it crosses the grid before the next surface. Small or distant cells may receive few samples. Increase `samples_per_tx` and check for convergence before interpreting a zero as an outage.

Full maps support gradients through beam weights, TX orientation and differentiable material parameters for fixed ray intersections and cell assignments. With `output="coverage"`, the solver reduces each batch without gradients. Use `tx_batch_size` to limit concurrent sites. Each active site still needs a full grid of powers.

## Check the model

Run `pytest python/tests/rt/test_transmission_map.py`. The tests check a lossless quarter-wave slab, oblique TE and TM transmission through one and two sheets, an absorber, batch reductions and finite differences. The CPU and CUDA tests compare the example with a committed Sionna RT 2.2.1 reference on the same Fibonacci lattice. To regenerate the reference in an environment with `sionna-rt==2.2.1`, run `python tools/fixtures/rt/transmission.py`.
