# Trace a single diffraction around a corner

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

## Model and verification

The solver extracts edges within each object, welds coincident vertices
for adjacency, and skips flat seams and non-manifold edges. A finite
edge contributes when its stationary diffraction point lies strictly
between the endpoints and both segments pass the scene visibility test.
The uniform theory of diffraction (UTD) determines the two-polarization
field for a single TX → edge → receiver path. Reflections, transmission
and scattering may contribute other paths. They cannot precede or follow
the diffraction on the same path. Paths already found by the ordinary
tracer take priority when a link reaches its path limit.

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
