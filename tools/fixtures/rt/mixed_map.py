"""Sample a planar map above two parallel sheets with Sionna RT 2.2.1."""

from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import sionna.rt as rt


def _sheet(folder, index, z):
    path = folder / f"sheet{index}.ply"
    path.write_text(f"""ply
format ascii 1.0
element vertex 4
property float x
property float y
property float z
element face 2
property list uchar int vertex_indices
end_header
-4 -4 {z}
4 -4 {z}
4 4 {z}
-4 4 {z}
3 0 1 2
3 2 3 0
""")
    return f"""<shape type="ply" id="mesh-sheet{index}">
      <string name="filename" value="{path}"/>
      <boolean name="face_normals" value="true"/>
      <ref id="mat-sheet" name="bsdf"/>
    </shape>"""


def main():
    release = version("sionna-rt")
    if release != "2.2.1":
        raise RuntimeError(f"Expected Sionna RT 2.2.1, found {release}")
    with TemporaryDirectory() as folder:
        shapes = [_sheet(Path(folder), i, z) for i, z in enumerate([0., .6])]
        scene = rt.load_scene_from_string(f"""<scene version="2.1.0">
          <bsdf type="itu-radio-material" id="mat-sheet">
            <string name="type" value="glass"/>
          </bsdf>
          {''.join(shapes)}
        </scene>""", merge_shapes=False)
    scene.frequency = 3.5e9
    material = rt.RadioMaterial("dielectric", thickness=.018, relative_permittivity=4., conductivity=.08)
    for obj in scene.objects.values():
        obj.radio_material = material
    scene.tx_array = rt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="VH")
    scene.add(rt.Transmitter("tx", position=[0., 0., .3]))
    solver = rt.RadioMapSolver()
    samples = 65536
    seeds = np.arange(8) + 21
    # TX inside the gap gives T and RT. TX above the sheets gives T and TR.
    values = []
    for tx_z, height in ((.3, .9), (.9, .15)):
        scene.get("tx").position = [0., 0., tx_z]
        maps = []
        for seed in seeds:
            result = solver(
                scene, center=[0., 0., height], size=[2., 2.], cell_size=[1., 1.],
                orientation=[0., 0., 0.], samples_per_tx=samples, max_depth=2,
                los=False, specular_reflection=True, refraction=True, seed=int(seed),
            )
            maps.append(result.path_gain.numpy().copy())
        values.append(maps)
    out = Path(__file__).resolve().parents[3] / "fixtures/rt/mixed_map.npz"
    np.savez_compressed(out, version=release, samples_per_tx=samples, seeds=seeds,
                        path_gain=np.array(values))


if __name__ == "__main__":
    main()
