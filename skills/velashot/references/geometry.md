# Geometry

```sh
cp skills/velashot/examples/bracket.vel .
./velashot frame bracket f0 target/bracket.png --size 960x540 --gpu
```

[bracket.vel](../examples/bracket.vel) is one part made in five ways. Meters, y up.

## Choose how to build it

| Shape | Use |
| --- | --- |
| Box, ball, capsule, cylinder | `mesh.box`, `sphere`, `capsule`. `mesh.slab(size, radius, segments)` has round edges |
| A plate with holes, a gear, a logo | an outline with `meshops.dot` or `roundedRect`, then `meshops.extruded` |
| A bottle, a cup, a wheel | `mesh.lathe` turns a profile around y |
| A cable, a pipe, a rail | `spline.section` for each point, then `spline.sweep` |
| Things that flow into each other, clean cuts | `packages/sdf`: add shapes, join or cut them, `sdf.mesh` |
| Soft, subdivided forms | `meshops.cageBox` or your own cage, `smoothed`, `cageMesh` |
| A whole machine | `packages/scenerig`: named parts that turn on each other |
| Screws, nuts, grilles | `meshops.hexNut`, `perforatedPlate` |

## Cut a hole

In `sdf` the program is written after its shapes: first two shapes, then what to do with them.

```vela
import sdf
import vec

fn ring() -> u64[] {
    ops = vector()
    sdf.addBox(mut ops, vec.V3(0.0, 0.0, 0.0), vec.V3(0.03, 0.03, 0.03), 0.004)
    sdf.addCylinder(mut ops, vec.V3(0.0, -0.1, 0.0), vec.V3(0.0, 0.1, 0.0), 0.012)
    sdf.addSubtract(mut ops)
    fault = sdf.problem(ops)
    if fault != "" { fail(fault) }
    g = sdf.grid(vec.V3(-0.04, -0.04, -0.04), vec.V3(0.04, 0.04, 0.04), 80, 80, 80)
    program = sdf.compile(ops)
    return sdf.mesh(program, sdf.distance, g)
}
```

The grid has to be larger than the shape, or the mesh has a hole at the border. `addSmoothUnion(mut ops, 0.008)` joins two shapes with a round seam.

## Place it

- `worldwide.place(mut d, m, pose, look)` shows a mesh once.
- `id = worldwide.store(mut d, m)` and then `worldwide.instance(mut d, id, pose, look)` show it many times and keep it once. A thousand bolts cost one bolt.
- Poses come from `mesh.at`, `mesh.yaw(pose, angle)`, `mesh.axisAngle` and `mesh.transform`, in radians.
- `worldwide.placeMoving` takes a mesh at the start and at the end of the shutter, `worldwide.moving` two poses of a stored one.

## Grow things

| Need | Package |
| --- | --- |
| Hair, fur, grass | `worldgroom`. `organicfuzz` puts short hair on a mesh |
| Trees and leaves, also in the wind | `organic`, `organicbark`, `organicleaf`, `organicwind` |
| Particles, sparks, dust | `particleemit`, `particle` |
| Stones and terrain | `riverstone`, `riverrock`, `fracturestone` |

## Bring in a file

`meshio.readGlb`, `readObj` and `readStl` read models. `scenemodel.place` puts a GLB with its materials and pictures into a scene. [model.vel](../examples/model.vel) does it in `setup`, with a file that another film wrote:

```sh
cp skills/velashot/examples/model.vel .
./velashot run bracket --export-glb target/bracket.glb --at f0
./velashot frame copper_relay f94 target/screen.png
./velashot frame model f0 target/model.png --size 960x540 --gpu
```

A model file brings no lamps, so light the scene yourself.

## Usual mistakes

- **Edges without a radius.** Every real edge has one. 0.5 to 2 mm on a thing of 10 cm catches light and makes it look real.
- **An open mesh for glass or for a rigid body.** Both need a closed one.
- **Sizes that are not meters.** Then blur, bumps, light and simulations are off by the same factor.
- **A flat side that looks round.** Take `meshops.creased(m, 30.0)` instead of `mesh.smoothNormals`.

## Check

Turn it once: three pictures from the front, the side and above, with a plain gray material. Then look at an edge up close with `--crop`, see [iteration](iteration.md#look-closer). `./velashot run bracket --stills target/b --at f0 --size 480x270 --spp 4 --json` counts objects and triangles. All functions are in [mesh.md](../../../docs/port/mesh.md).
