# Map reflection, transmission and scattering

Each panel below shows received power on the same horizontal plane at
1.5 m. The white triangle marks a 20 dBm transmitter. The turquoise lines
are 4 m high walls, with a 1.5 m doorway in the partition. All six panels
use the same dBm scale. Grey indicates zero computed power. A sampled
component can miss a small cell even when a physical path exists.

![Direct power through a doorway, reflected, transmitted and scattered contributions, and combined coverage at two interaction depths](propagation.png)

The doorway admits direct paths to a narrow region on the right. The
partition transmits power to other parts of the room. The final panel
also includes paths that touch two surfaces, such as rays that reflect
off an outer wall before crossing the partition. Reproduce the figure
on CPU with `python tools/propagation_maps.py` and the plot extra.
The script launches 1,048,576 rays per sampled map at 3.5 GHz with 25 cm cells.

## A single sheet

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
- For transmission alone, keep `refraction=True` and `specular_reflection=False`. Setting `refraction=True` alone still leaves transmission disabled. Mesh measurement surfaces support direct paths only.

## Combine paths on one grid

Reuse the scene above. Give the sheet a nonzero scattering coefficient.
A second wall would allow paths to interact with both surfaces.

```python
scene.get("reflector").radio_material.scattering_coefficient = .55
options = dict(
    center=[0., 0., .15], size=[2., 2.], cell_size=[.25, .25],
    samples_per_tx=65_536, max_depth=2, reflection_model="jones",
    specular_reflection=True, transmission=True, refraction=True,
    diffuse_reflection=True, seed=42,
)
coverage = rt.RadioMapSolver()(scene, output="coverage", **options)
print(coverage.explain([0., 0., .15]))
```

Keep `reflection_model="jones"` for the following configurations.
All allow the direct contribution to be switched on or off with `los`.

| Surface contributions | `specular_reflection` | `transmission` | `refraction` | `diffuse_reflection` |
| --- | --- | --- | --- | --- |
| Specular only | True | False | False | False |
| Transmission only | False | True | True | False |
| Diffuse only | False | False | False | True |
| Specular and diffuse | True | False | False | True |
| Specular and transmission | True | True | True | False |
| All three | True | True | True | True |

Each hit uses one unit of depth. At every surface the solver follows
each enabled branch, retaining its Jones field. Sionna RT samples an
event at each interaction. Our solver enumerates the events, so each
branch carries its actual power without an inverse probability factor.
The results converge in expectation, with different sampling variance.
A path contributes when its segment crosses the measurement plane
before the next surface. Independent paths add in power.

The number of branches can grow exponentially with depth. Start with
one or two hits, then vary `max_depth` and `samples_per_tx` separately.
A depth-first traversal keeps pending siblings on a stack. Gradient
calculations also retain intermediate tensors for backward passes.

## Diffuse scattering and seeds

The scattering coefficient S controls the split of reflected power.
The specular branch keeps a fraction 1 − S². The diffuse branch carries
the remaining S² according to the material's scattering pattern. A
smooth material with S = 0 has zero diffuse contribution.

Each diffuse hit draws one uniform direction on the incident hemisphere.
The material receives the incoming ray's solid angle, initially 4π/N for
N launch directions. After a diffuse hit the solid angle becomes 2π.
The response depends on incident polarization, so the solver propagates
each polarization separately and combines the complex beam components
when measuring power.

`seed` controls diffuse directions only. A local PyTorch generator starts
from the same seed for each transmitter, keeping trials comparable across
TX batch sizes and selective recomputation. Co-located transmitters can
therefore have correlated sampling errors. To estimate sampling uncertainty,
repeat the solve with several seeds and average power in watts. A fixed seed
does not imply identical random directions on CPU and CUDA.

## Material and grid assumptions

Following Sionna RT 2.2.1, each surface represents an entire slab. Its Jones matrix accounts for incidence angle, polarization, conductivity, permittivity, thickness and internal reflections using ITU-R P.2040. The outgoing ray continues in the incident direction. Model each wall as a single sheet. A solid mesh with separate front and back faces counts as two slabs. Keep successive intersections and the measurement plane more than 1 mm apart along a ray to clear the self-intersection tolerance.

[Per-site beams](multi-tx.md#beams-interference-and-limits) combine fields coherently at launch. The solver always uses Jones transport for transmission, independent of `reflection_model`. Each ray contributes power when it crosses the grid before the next surface. Small or distant cells may receive few samples. Increase `samples_per_tx` and check for convergence before interpreting a zero as an outage.

Full maps support gradients through beam weights, TX orientation and differentiable material parameters for fixed ray intersections and cell assignments. With `output="coverage"`, the solver reduces each batch without gradients. Use `tx_batch_size` to limit concurrent sites. Each active site still needs a full grid of powers.

## Check the model

Run `pytest python/tests/rt/test_transmission_map.py`. The tests check a lossless quarter-wave slab, oblique TE and TM transmission through one and two sheets, an absorber, batch reductions and finite differences. The CPU and CUDA tests compare the example with a committed Sionna RT 2.2.1 reference on the same Fibonacci lattice. To regenerate the reference in an environment with `sionna-rt==2.2.1`, run `python tools/fixtures/rt/transmission.py`.

The [mixed-path tests](../python/tests/rt/test_mixed_map.py) isolate
reflection followed by transmission and the reverse order with two parallel
sheets. A lossless quarter-wave slab at normal incidence transmits 64%
and reflects 36% of the power. An additional mixed path contributes the
product of those factors. A second check compares eight independent
Sionna RT 2.2.1 seeds with the split branches at 65,536 samples per TX.

The [diffuse tests](../python/tests/rt/test_diffuse_map.py) check Lambertian
normalization, polarization, gradients, occlusion and the mean received
gain across 16 seeds, three transmitters and four cells. The statistical
test allows up to five combined standard errors and 7% relative error.
Regenerate the reference arrays with `tools/fixtures/rt/mixed_map.py`
and `tools/fixtures/rt/diffuse_map.py` in the reference environment.
