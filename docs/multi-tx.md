# Multi-transmitter coverage

[Sionna RT 2.2.1](https://github.com/NVlabs/sionna-rt/blob/v2.2.1/src/sionna/rt/radio_map_solvers/radio_map_solver.py) supports multiple transmitters, including per-transmitter precoders. Its sampler launches a ray budget proportional to the number of transmitters. Here you can limit the number of transmitters in a batch, then compare changes in power without tracing the same geometry again.

## Two sites, two beams

```python
import torch
import sionna_rs.rt as rt

scene = rt.load_scene(rt.scenes.simple_street_canyon)
scene.frequency = 3.5e9
scene.tx_array = rt.PlanarArray(num_rows=1, num_cols=2, pattern="iso", polarization="V")
scene.add(rt.Transmitter("west", position=[-53., 0., 12.], power_dbm=30.))
scene.add(rt.Transmitter("east", position=[53., 0., 12.], power_dbm=30.))
weights = torch.tensor([[1., 1.], [1., 1j]]) / 2**0.5
coverage = rt.RadioMapSolver()(
    scene, center=[0., 0., 1.5], size=[160., 100.], cell_size=[1., 1.],
    max_depth=0, precoding_vec=weights, tx_batch_size=1,
)
assert coverage.tx_names == ("west", "east")
east_sinr = coverage.transmitter_radio_map("sinr", "east")
reduced = coverage.with_tx_powers_dbm({"east": 20.})
print("Changed cells", int((coverage.cell_ind != reduced.cell_ind).sum()))
```

- Rows follow scene insertion order. `tx_batch_size` bounds temporary transmitter batches. A final short batch is allowed. The output still contains all transmitters, and gradients can retain intermediate tensors. The default uses one batch.
- Arrays share the scene's layout. For LoS, use weights of shape `[antennas]` or `[transmitters, antennas]`, ordered by polarization then element. Element contributions combine coherently within each site. Weight norms affect transmitted power. Use unit norms to compare beams at fixed power. Without explicit weights a multi-element transmitter uses only its element pattern and emits a warning.
- Each transmitter is an independent co-channel source. SINR includes every other transmitter and thermal noise, including interference from other batches. The solver does not model phase synchronization across sites or joint transmission.
- `cell_ind` chooses the highest RSS. `tx_association("path_gain")` ignores transmit powers. Both use -1 for uncovered cells and the first row for ties. To handle sites with no eligible samples, call `sample_positions(10, metric="rss", return_valid_counts=True)`. Empty rows contain NaN positions and -1 indices. The default two-result API raises for those sites.
- Maps retain solve-time transmitter positions, powers and thermal noise. `with_tx_powers_dbm` returns a new view with shared path gains. Set a site's power to `-torch.inf` to mute it. Recompute after changing beams, placement, frequency or geometry.
- Planar reflections use the existing specular models. Explicit `refraction=False` selects the fused scalar reflectivity approximation at 45 degrees. With the default flags, the angle-dependent reflection path warns that it omits refracted power. Refraction alone, diffuse maps and precoding with bounces are unsupported.

## Reproduce the checks

The committed three-site fixture comes from `python tools/fixtures/rt/multi_tx.py` with Sionna RT 2.2.1. It records 24 cells with varying powers at 3.5 GHz. The comparison allows 5% relative error because the reference estimates a cell average using 100,000 rays per transmitter and this implementation evaluates the cell center. The serving indices must match exactly. Run `pytest python/tests/rt/test_multi_tx.py python/tests/rt/test_precoding.py`.

For memory and latency, run `python bench/rt/multi_tx.py --device cuda`. The default case uses 32 sites, four elements per site and 128 × 128 cells. The report checks path gains against the unbatched result and measures incremental peak allocated PyTorch memory during inference. It excludes driver allocations, the prebuilt scene, gradient storage and derived metrics.

For an interactive example with four single-antenna sites, install the [viewer dependencies](visualization.md) and matplotlib. Run `python tools/multi_tx_scene.py`, then `rerun dist/examples/street.rrd`. The PNG compares direct-path service areas before and after reducing one site's power. The recording shows the original map and a separate path solve with up to one reflection. Each 2 m cube marks a sample where the strongest two nonzero signals differ by at most 3 dB. The five sampled heights are 3, 5, 7, 9 and 11 m. This threshold illustrates potential overlap. Actual handover also depends on mobility and network policy.

Open `dist/examples/east-rss.rrd` for the East site's received power in dBm, including cells served by other sites. Open `dist/examples/best-sinr.rrd` for the highest SINR across the four sites in dB. Both use the original 30 dBm per-site powers and include a legend.
