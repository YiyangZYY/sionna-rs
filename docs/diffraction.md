# Trace diffraction around a corner

![Direct power, first-order diffraction and the sum of the two powers on the same scale](diffraction.png)

A vertical edge at the origin separates two perpendicular faces in turquoise.
The white triangle marks the transmitter. The diagonal boundary in the first
panel is the end of direct visibility. In the third panel, receivers above
the horizontal wall on the right receive diffracted power in the shadow.
Grey indicates zero computed power. The lower right quadrant lies inside
the wedge. Reproduce the figure with `python tools/diffraction_maps.py`
and the plot extra.

## Compare one channel with a power map

```python
import sionna_rs.rt as rt

net = rt.Network.from_scene(rt.scenes.simple_wedge)
scene = net.scene
scene.frequency = 3.5e9
scene.tx_array = rt.PlanarArray(1, 1, pattern="iso", polarization="V")
scene.rx_array = rt.PlanarArray(1, 1, pattern="iso", polarization="VH")
net.add_sites([[-10., -10., 2.]], names=["west"], power_dbm=20.)
scene.add(rt.Receiver("corner", [10., 5., 1.5]))

options = dict(max_depth=1, diffraction=True, specular_reflection=False, refraction=False)
link = rt.PathSolver().solve_pairs(scene, [("west", "corner")], **options)["west", "corner"]
print(link.tau[link.valid] * 1e9)  # nanoseconds
print(link.a_complex.shape)       # RX, RX ports, TX, TX ports, paths

grid = dict(center=[0., 0., 1.5], size=[30., 30.], cell_size=[.25, .25])
coverage = net.coverage(**grid, **options)
print(coverage.explain([10., 5., 1.5]))
```

Both calls include direct paths by default. Use `los=False` to isolate the
diffracted component in this example. Add `edge_diffraction=True` to include
open mesh boundaries such as the rim of a screen. This requires
`diffraction=True`. Depth zero keeps only the requested direct paths.

## Combine a reflection with a diffraction

![Two plan views of the solved paths. The ray reflects from the panel first on the left and diffracts at the corner first on the right.](reflected-diffraction.png)

The orange square marks the specular reflection on a finite panel at
X = −5 m. The purple diamond marks diffraction at the vertical corner.
With identical endpoints the two arrivals differ by about 2.37 ns.
The diagram projects the solved three-dimensional paths onto the XY plane.
Run `python tools/reflected_diffraction.py` to reproduce it.

Use `reflected_diffraction=True` on `PathSolver` or `solve_pairs` to trace
both orders. The example below uses an enclosed scene and selects only
the paths with both interactions.

```python
import sionna_rs.rt as rt
from sionna_rs.rt.constants import InteractionType

scene = rt.load_scene(rt.scenes.box_knife, merge_shapes=False)
scene.tx_array = scene.rx_array = rt.PlanarArray(1, 1, pattern="iso", polarization="VH")
scene.add(rt.Transmitter("tx", [4., 1., 4.]))
scene.add(rt.Receiver("rx", [-4., 1., 3.]))
paths = rt.PathSolver()(
    scene, max_depth=2, samples_per_src=4096, los=False, refraction=False,
    specular_reflection=True, diffraction=True, reflected_diffraction=True,
)
first, second = paths.interactions[0, 0]
r, d = InteractionType.SPECULAR, InteractionType.DIFFRACTION
for a, b in [(r, d), (d, r)]:
    mask = paths.valid[0, 0] & (first == a) & (second == b)
    print(paths.tau[0, 0, mask] * 1e9)
```

The option requires `max_depth >= 2`, `specular_reflection=True` and
`diffraction=True`. Each candidate uses one mirror plane and one finite
edge. The solver mirrors the endpoint next to the reflection, finds the
stationary point on the edge, and checks the mirror hit against the
actual mesh. It tests all three physical segments for obstructions.
UTD spreading uses the full distance on each side of the wedge.

For one TX, the upper bound on candidates is twice the product of target
count, edge count and distinct plane count. The solver rejects impossible
edge and plane pairs using the wedge faces and finite mirror bounds. It
tests up to 65,536 candidates per batch and retains visible paths.
In the original flat search on the
[street canyon](../python/tests/rt/test_wedge_pruning.py) with cars,
16 receivers, 216 edges and 101 planes, this reduced the number of rays
sent to the closest-hit query from 33,104 to 3,791 on CPU. All 709 visible
paths matched the exhaustive search, including their order.

### Search a city mesh

The solver indexes bounding boxes of finite edges in a tree when the
number of wedge and plane pairs reaches 16,384 on CPU or 65,536 on CUDA.
It clips possible segments between a terminal image and each edge box
against the mirror bounds, testing the two interaction orders separately.
Each geometry snapshot builds the
index once. Planar maps stream accepted paths in groups of at most
65,536. Channel queries restore the original order before truncating.

The [search benchmark](../bench/rt/reflected_diffraction.py) compares
this index with the flat search above on CPU with four threads. Both
use the same edges and planes. Every returned field, including vertex
coordinates and path order, matched exactly in each case.

| Scene | Targets | Flat candidates | Tree candidates | Visible paths | Flat time | Tree time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Street with cars | 16 | 204,448 | 82,368 | 709 | 58.85 ms | 36.96 ms |
| Munich | 1 | 187,383,106 | 6,089,406 | 2 | 81.96 s | 9.60 s |

```bash
python bench/rt/reflected_diffraction.py
python bench/rt/reflected_diffraction.py --scene munich
```

Street times are medians of three runs. On the shared RTX 3080 the same
street test, run with `--device cuda`, took 44.15 ms for flat search and
81.95 ms for the tree. The smaller candidate count did not offset the
additional kernel launches. The default CUDA threshold keeps this scene
on flat search. Both searches share work across nearby map cells.

Munich uses the local Sionna RT scene in `refCode` and one run per mode,
from (0, 0, 30) to (25, 5, 1.5) m.
The first indexed solve includes tree construction. Both modes exclude
edge and plane extraction. The Munich mesh has 29,737 edges and 34,342
planes. The reduction depends on geometry. Overlapping mirror bounds
can still require testing nearly all pairs.

Start with selected links or small grids. Under the channel path limit,
ordinary paths take priority, followed by single-edge paths and then
two-interaction paths. Higher depths do not add more reflections on
diffracted paths.

The [Sionna RT 2.2.1 fixture](../tools/fixtures/rt/reflected_diffraction.py)
covers 38 paths across four links. The [comparison](../python/tests/rt/test_reflected_diffraction.py)
pairs each path by interaction order and both vertices, then compares
delays and the four complex polarization coefficients with the carrier
phase removed. Sionna applies a 1 mm ray offset at the edge. The analytic
solver uses the exact edge. The test allows 1.1 mm coordinate differences,
a relative delay tolerance of 10⁻⁶ and a relative field tolerance of 1%
with an absolute tolerance of 10⁻¹⁰.

## Map the contribution of reflected diffraction

![Power at 1.5 m from an edge alone, both orders of mirror and edge, and their sum](reflected-diffraction-maps.png)

The white triangle marks a 20 dBm transmitter in the enclosed knife-edge
scene at 3.5 GHz. Grey cells have zero computed power. Subtract the two
maps in watts before converting to dBm to isolate the extra paths in the
middle panel. Run `python tools/reflected_diffraction_maps.py` to draw it.

```python
import sionna_rs.rt as rt

scene = rt.load_scene(rt.scenes.box_knife, merge_shapes=False)
scene.frequency = 3.5e9
scene.tx_array = rt.PlanarArray(1, 1, polarization="V")
scene.set_transmitters([[4., 1., 4.]], powers_dbm=20.)
grid = dict(center=[0., 0., 1.5], size=[10., 10.], cell_size=[.125, .125],
            max_depth=2, los=False, refraction=False, samples_per_tx=0,
            diffraction=True, specular_reflection=True, reflection_model="jones")
solver = rt.RadioMapSolver()
single = solver(scene, **grid)
combined = solver(scene, reflected_diffraction=True, **grid)
extra_watts = combined.rss - single.rss
```

With zero launches the solver evaluates the requested diffraction paths
analytically. Increase `samples_per_tx` to add sampled specular rays.
`Network.coverage` accepts the same flags. A prepared sweep retains its
original edges and mirrors when a transmitter moves. Adaptive coverage
evaluates the deterministic terms once and refines the sampled terms only.

[Map tests](../python/tests/rt/test_reflected_diffraction_map.py) compare
the extra power with the Sionna RT 2.2.1 path fixture at its receiver
locations, allowing 1% relative error. They also compare complex beam
gradients with those from the per-link fields.

## Single-edge model and verification

The solver extracts edges within each object, welds coincident vertices
for adjacency, and skips flat seams and non-manifold edges. A finite
edge contributes when its stationary diffraction point lies strictly
between the endpoints and both segments pass the scene visibility test.
The uniform theory of diffraction (UTD) determines the two-polarization
field for a single TX → edge → receiver path. Use the explicit reflected diffraction option
above to add a specular bounce. Diffuse scattering and transmission
remain separate from diffracted paths.

The planar solver adds individual path powers at each cell center. It
evaluates the TX beam and sums the outgoing field power over both
polarizations. For coherent channel calculations use `Paths.cir` or
`Paths.cfr`. Wedge enumeration is deterministic. Increasing the launch
sample count affects only sampled surface interactions. Work grows with
the product of transmitters, edges and targets. Use selected links,
small regions or tiled coverage for detailed meshes.

The [reference generator](../tools/fixtures/rt/diffraction.py) runs Sionna
RT 2.2.1 on two transmitters and three receivers with dual-polarized
isotropic arrays. [Path tests](../python/tests/rt/test_diffraction_paths.py)
compare diffraction points, delays and all four polarization coefficients
after removing each link's first-arrival phase. [Map tests](../python/tests/rt/test_diffraction_map.py)
compare cell power against beamformed channels and verify selective
recomputation on a frozen deployment. This checks center samples against
paths. The native Sionna RT radio map estimator uses a different sampling
procedure.
