# Materials

```sh
cp skills/velashot/examples/shelf.vel .
./velashot frame shelf f0 target/shelf.png --size 960x540 --gpu
./velashot catalog --package materialcatalog
```

[shelf.vel](../examples/shelf.vel) shows brass, oak, leather, glass, lacquer and wet stone under one light.

## Start with a finished one

`materialcatalog.bake` paints a complete material with color, roughness and bumps: metals, woods, cloth, leather, stone, plaster, lacquer and more. The names are in `materialcatalog.Kind`. Bake it once in `setup`, as `shelf` does.

## Write your own

```vela
import material
import vec
import worldwide

fn lacquer(mut d: vectors) -> u64 {
    m = material.spec()
    vec.store(mut m, material.albedo, vec.V3(0.04, 0.15, 0.10))
    m[material.roughness] = floatBits(0.5)
    m[material.clearcoat] = floatBits(1.0)
    m[material.coatRoughness] = floatBits(0.04)
    return worldwide.surface(mut d, m)
}
```

| Material | Set |
| --- | --- |
| Metal | `metallic` 1, `albedo` is the color of its reflection. Steel 0.56 0.57 0.58, gold 1.0 0.71 0.29, copper 0.95 0.64 0.54 |
| Paint, plastic | `roughness` 0.3 to 0.6 |
| Lacquer, varnish, car paint | a rough color below, `clearcoat` 1 and `coatRoughness` 0.02 to 0.08 above |
| Clear glass | `roughness` 0, `ior` 1.5, `transmission` 1. A closed mesh and `o[traceplan.bounces] = 12` |
| Tinted glass, water, juice | the same with `sigmaA`, what each unit of length takes away. For a thing of 10 cm start near 10 |
| A window pane | `thinThickness`, so that no closed mesh is needed |
| Skin, wax, milk | `subsurface`, or `subsurfaceRadius` in scene units |
| Cloth | `fuzzWeight` 0.2 to 0.5 with `roughness` above 0.4, or `textureweave` |
| Soap, oil, burnt steel | `filmThickness` in nanometers, 200 to 600 |
| A lamp | `emission`. For light that has to reach other things, use a [real light](lighting.md) too |
| Wet or dirty | `wetness` and `weathering`, both 0 to 1, add noise by themselves |

`albedo` is linear. White paper is 0.8 and coal is 0.04. Nothing real is 0 or 1. A color picker gives other numbers, so turn those into linear ones with `color.srgb`.

## Pictures

`picture.load` reads PNG, JPEG, HEIC and WebP. `worldwide.texture` adds it to the scene, and its result goes into a map word:

```vela
import material
import picture
import vec
import worldwide

fn printed(mut d: vectors, path: string) -> u64 {
    paper = picture.load(path, picture.Use.Color)
    m = material.spec()
    vec.store(mut m, material.albedo, vec.V3(1.0, 1.0, 1.0))
    m[material.albedoMap] = worldwide.texture(mut d, paper)
    m[material.roughness] = floatBits(0.6)
    return worldwide.surface(mut d, m)
}
```

- Load pictures in `setup` or `assets`, never in `paint`.
- The map multiplies `albedo`, so leave that at 1.
- Normals, roughness and masks are `picture.Use.Data`. They are numbers and not colors.
- **V goes up on a mesh.** 0, 0 is the lower left corner of the picture. If it stands on its head, swap V.
- A screen shines, so its picture belongs into `emissiveMap`, as in [model.vel](../examples/model.vel).

 Without UVs, `triplanarScale` lays a map onto a mesh from three sides. `packages/texturegen` paints noise, bricks and stains without any file.

## Wear

`materialwear.worn(mesh, materialwear.options())` darkens the hollows of a mesh and polishes its edges. Place the result with `worldwide.placePainted`.

## Usual mistakes

- **One roughness all over.** Real things have fingerprints, dust and polish. Use a map, wear or `weathering`.
- **Black glass.** The mesh is open, or light runs out of `bounces`.
- **A chrome ball with nothing to reflect.** Metal shows its surroundings. Give it a dome or panels, see [lighting](lighting.md).
- **Colors from a color picker as `albedo`.** They come out pale.

## Check

Look at the material on a ball, under one soft light and in front of a dark and a bright part of the room. Then look at it at the size it has in the film. `./velashot probe --section materials` prints the finished ones.
