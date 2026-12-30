# Trace selected transmitter–receiver links

Use `PathSolver.solve_pairs` when each receiver needs a channel to just a few
sites, for example its serving site and a handover candidate. Supply
`(transmitter_name, receiver_name)` pairs. The returned dictionary follows
request order and maps each pair to a regular `Paths` object.

```python
import torch
import sionna_rs.rt as rt

scene = rt.load_scene(rt.scenes.simple_reflector)
scene.rx_array = rt.PlanarArray(1, 1)
scene.tx_array = rt.PlanarArray(1, 2)
scene.set_transmitters(
    [[-1., 0., 1.], [1., 0., 1.]],
    names=["west", "east"],
    arrays=[rt.PlanarArray(1, 4), None],
)
scene.add([rt.Receiver("alice", [0., .5, 1.]), rt.Receiver("bob", [0., 1., 1.])])

pairs = [("west", "alice"), ("east", "alice"), ("west", "bob")]
links = rt.PathSolver().solve_pairs(
    scene, pairs=pairs, max_depth=1, samples_per_src=2048, refraction=False,
)
assert list(links) == pairs
assert [p.num_tx_ant for p in links.values()] == [4, 2, 4]

for pair, paths in links.items():
    delays = paths.tau[paths.valid]
    h = paths.cfr(torch.tensor([-15e3, 0., 15e3]))
    print(pair, delays * 1e9, h.shape)
```

Each result keeps singleton RX and TX axes. For synthetic arrays, `tau` and
`valid` have shape `[1, 1, paths]` and `a_complex` has shape
`[1, rx_ports, 1, tx_ports, paths]`. Use `valid` to ignore padding and identify
blocked links. The solver uses each site's own array when set, otherwise
`scene.tx_array`. All receivers share `scene.rx_array`. Unknown names and
duplicate pairs raise `ValueError` before tracing. An empty request returns `{}`.

## Cost and limits

The solver groups the selected receivers by transmitter and reuses the scene's
geometry index and device objects without changing the scene. In the example,
west traces to both receivers in one pass and east traces only to Alice.
The same keyword options apply as for `PathSolver()(scene)`. Use `max_depth=0`
for direct visibility. Use [diffraction](diffraction.md) to trace around corners, optionally adding a specular bounce with `reflected_diffraction=True`. Per-element tracing remains unavailable.

Results for one transmitter share tensor storage and the autograd graph.
Combine per-link losses before calling `backward()`. To bound memory across
many sites, request groups of transmitters separately and consume each group
before the next call. For all links with a common TX array, the dense solver
can batch transmitters together and may be faster.
