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

For one TX, the candidate count is twice the product of receiver count,
edge count and distinct plane count. The solver processes up to 65,536
candidates at a time, retaining visible paths. Start with selected links
on a small mesh. The ordinary paths take priority under the path limit,
followed by single-edge paths and then the two-interaction paths.
Higher depths do not add more reflections on diffracted paths. The
planar map solver supports single-edge power only.

The [Sionna RT 2.2.1 fixture](../tools/fixtures/rt/reflected_diffraction.py)
covers 38 paths across four links. The [comparison](../python/tests/rt/test_reflected_diffraction.py)
pairs each path by interaction order and both vertices, then compares
delays and the four complex polarization coefficients with the carrier
phase removed. Sionna applies a 1 mm ray offset at the edge. The analytic
solver uses the exact edge. The test allows 1.1 mm coordinate differences,
a relative delay tolerance of 10⁻⁶ and a relative field tolerance of 1%
with an absolute tolerance of 10⁻¹⁰.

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
