# surface

Sculpting with signed distances, textures, skies and materials. Run `./velashot test sdf texture texturegen textureweave texturevelvet texturemineral texturesky material materialoptics materialvolume materialwear materialfoliage materialswatch materialcatalog`, which takes about 5 seconds.

## Coverage

| Upstream file | State | Notes |
| --- | --- | --- |
| geometry/sdf/sdf3d.blood | done | Postfix programs and the dense mesher |
| geometry/sdf/sdf3d_ops.blood | done | |
| geometry/sdf/sdf3d_mc.blood | done | Marching cubes and surface nets |
| geometry/sdf/sdf3d_mc_table.blood | done | |
| geometry/sdf/sdf_grid.blood | done | Sparse bricks, up to 1024 cells along each axis |
| geometry/sdf/sdf3d_tests.blood | done | |
| shading/texture/tex2d.blood | done | The `upload_*` calls became `material.addMap` |
| shading/texture/tex2d_color.blood | done | The `upload_*` calls became `material.addMap` |
| shading/texture/tex2d_filter.blood | done | |
| shading/texture/tex2d_gen.blood | done | In `texturegen`, drawing in `texture` |
| shading/texture/tex2d_inpaint.blood | done | In `texture` |
| shading/texture/tex2d_mineral.blood | done | In `texturemineral`, its material in `materialswatch.mineral` |
| shading/texture/tex2d_mineral_kernels.blood | done | In `texturemineral` |
| shading/texture/tex2d_mineral_lime.blood | done | In `texturemineral` |
| shading/texture/tex2d_mineral_tests.blood | done | One outline test steps 12 instead of 6 micrometers, with twice the allowance |
| shading/texture/tex2d_tests.blood | done | |
| shading/texture/tex2d_weave.blood | done | In `textureweave` and `texturevelvet` |
| shading/texture/tex2d_weave_tests.blood | done | |
| shading/texture/sky_hdr.blood | done | In `texturesky` |
| shading/texture/sky_hdr_clouds.blood | done | In `texturesky` |
| shading/texture/sky_hdr_tests.blood | done | |
| shading/materials/material3d.blood | done | In `material`. Packing for the GPU is left out, because the flat record replaces it |
| shading/materials/material_masks.blood | done | In `material` |
| shading/materials/weathering.blood | done | Settings and flags in `material`, the wear of a mesh in `materialwear`. The shading of stains and grime belongs to the tracer |
| shading/materials/dielectric.blood | done | In `materialoptics` |
| shading/materials/hair_pigment.blood | done | In `materialoptics` |
| shading/materials/tex3d.blood | done | In `materialvolume` |
| shading/materials/medium.blood | done | In `materialvolume` |
| shading/materials/paint3d.blood | done | In `materialwear`. For a shutter mesh, check the same paint against both poses |
| shading/materials/foliage_maps.blood | done | In `materialfoliage` |
| shading/materials/swatch3d.blood | done | In `materialswatch`. Its GLB test belongs to `meshio` |
| shading/materials/pbr_swatch3d.blood | done | In `materialswatch`, with the sealed BMSW cache |
| shading/materials/adapter.blood | done | In `materialcatalog` |
| Blood's pkg/materials | done | Numbers and baking in `materialcatalog`, the 19 recipes in `materialrecipe`, both under the test of `materialcatalog` |

The checks of `verify/scene/scene3d_material.blood` and `scene3d_mat_ext.blood` are in `material.problems`. Nothing draws these materials with light yet. That is the tracer's work.

## Functions

Buffers are `u64[]` with doubles written by `floatBits`. Seeds count in their low 32 bits. Functions that take `workers` give the same bits for any number of them.

### The material record

`material.spec()` returns a gray material of `material.size` = 192 words. Constants such as `material.albedo` name the words, and the file documents each one. The first 12 words have the order of today's World material, and words 12 to 15 are zero by default. 188 words are in use. Doubles hold numbers, and plain integers hold switches, groups and map words.

| Function | Returns |
| --- | --- |
| `spec()`, `copy(m)`, `put(mut m, word, x)`, `putAll(mut m, word, x)`, `real(m, word)` | make, write and read a record |
| `problem(m)`, `problems(m, mut list)` | the first fault or all of them, `""` for none |
| `prepared(m)` | the copy that a renderer reads: Abbe number to dispersion, pigment to color, idle settings to zero |
| `intern(mut list, m)` | the index of an equal material in a list, added when new |
| `weather(m)`, `extended(m)`, `masked(m)`, `woven(m)` | which costly parts a material needs |

### Maps

All maps of a scene live in one `vector`, up to 2048 of them. A map word holds the number and the wrap modes, and zero means no map.

| Function | Returns |
| --- | --- |
| `material.addMap(mut maps, texture)` | a map word. sRGB textures turn linear |
| `material.sealed(maps)` | the bank as `u64[]`, for reading |
| `material.look(bank, map, u, v, level)` | `texture.Rgba` at mesh UVs, white without a map |
| `material.levelOf(bank, map, footprint)` | the mip level for a footprint in UV units |
| `material.wrapped(map, u, v)` | the map with other wrap modes |
| `material.mask(map, channel)`, `maskRgb`, `invert`, `replace`, `triplanar`, `meshUv` | a mask word for one of the 23 mask slots |
| `material.maskValue(bank, mask, base, spot, p, n)`, `maskColor` | a parameter after its mask. `Spot{u v scale footprint pitch}` |

Normal maps hold -1 to 1. `texture.fromNormal8` decodes one from a file.

### Shapes

| Function | Returns |
| --- | --- |
| `sdf.addSphere(mut ops, …)` to `addOnion`, `sdf.compile(ops)`, `sdf.distance(program, p)` | a shape as data |
| `sdf.sphere`, `roundBox`, `capsule`, `torus`, `cylinder`, `plane`, `sminQuad`, `smaxCubic`, `onion`, `repeat`, `flakes`, `carveCrack`, … | distances for your own field `fn(u64[], vec.V3) -> f64` |
| `sdf.grid(low, high, nx, ny, nz)` | a sampling box with options in named words |
| `sdf.mesh(data, field, grid)`, `sdf.meshParallel(data, field, grid, workers)` | a closed Mesh with UVs |
| `sdf.dense(…)`, `sdf.samples(…)` | the older dense mesher |
| `sdf.recomputeNormals`, `sdf.perturbNormals`, `sdf.extrudeWall`, `sdf.project` | |
| `sdf.toGrid`, `sdf.fromGrid` | the shared Grid layout |

### Textures

| Function | Returns |
| --- | --- |
| `texture.make`, `fill`, `bake`, `bakeRgba`, `bakeRows` | a texture |
| `texture.sample`, `sampleRgba`, `sampleLevel`, `sampleRgbaLevel`, `mips`, `resize` | filtered reads |
| `texture.add` to `texture.smooth`, `blurGaussian`, `blurBilateral`, `convolve`, `unsharpRatio`, `inpaint`, `drawHem` to `drawRect`, `vignette` | image operations |
| `texture.toNormal(height, strength)`, `toSlope`, `slopeToNormal` | normals from height |
| `texture.toPicture(t)` | RGB bytes for `png.encode` |
| `texture.channel(t, c)`, `part(t, first, n)` | channels of a sheet |
| `texturegen.fbmTile`, `worleyTile`, `curlWarp`, `glitter`, `periodicPerlin`, `periodicValue`, `periodicFbm`, `periodicSites`, `gabor` | noise that tiles |
| `textureweave.weave(kind, w, h, spec, workers)`, `texturevelvet.nap(w, h, spec, workers)` | a sheet of cloth |
| `texturemineral.tile(kind, spec, workers)` | a sheet of stone, sand, concrete or plaster |
| `texturesky.bake(w, h, spec, workers)` with `spec()`, `desertNoon()`, `goldenHour()`, `blueHour()`, `overcast()` | a panorama in linear light |

### Material makers

| Function | Returns |
| --- | --- |
| `materialcatalog.spec(kind, unit)` | one of 20 measured materials, `unit` meters to a scene unit |
| `materialcatalog.bake(mut maps, kind, w, h, unit, seed, workers)` | the same with maps |
| `materialcatalog.find(slug)`, `slug`, `label`, `family`, `tileOf`, `sheet`, `physical` | |
| `materialswatch.bake(mut maps, sheet, wide, high)` | a swatch from a sheet of 5 or 10 channels |
| `materialswatch.apply(mut m, swatch, unit)`, `projected(mesh, swatch, origin, u, v, unit)` | bind it, and lay it on a mesh in true size |
| `materialswatch.encode(bank, swatch)`, `decode(mut maps, bytes, mut swatch)` | the BMSW cache |
| `materialswatch.mineral(mut maps, tile, size, diffuse)` | the material of a mineral tile |
| `materialfoliage.elm()`, `add(mut maps, sheet)`, `apply(mut m, leaf)` | an atlas of four elm leaves |
| `materialwear.worn(mesh, options)`, `paint(mesh)`, `painted(mesh, paint)` | color, roughness and metal for each vertex |
| `materialvolume.make(nx, ny, nz)`, `add(mut maps, volume)`, `medium()`, `apply(mut m, medium, id, low, high)`, `inside(bank, m, p)` | smoke and cloudy glass |
| `materialoptics.boundary(cosine, eta)`, `ggxLobe`, `preset(shade)`, `pigmentSigma`, `bundle` | Fresnel, highlights and hair |

## Differences

- **Everything runs in `f64`.** Upstream uses `f32`. Sizes and heights that overflow upstream's `f32`, such as a swatch 1e-40 meters wide, bake here.
- **Maps keep full precision.** Upstream stores 8 or 16 bits a channel. Only the BMSW cache and the byte exports round.
- **Wrap modes** come from the texture header instead of an argument.
- **Mip levels** come from a box filter. Upstream asks Metal for them.
- **Workers** are processes that exchange files in `/tmp`.
- **The elm atlas has a fourth map** with the outline alone, because upstream's alpha map reads red and its atlas keeps the outline in alpha.
- **A catalog entry is a material in meters** instead of a second record type. The thread pitch appears only as `textureScale`.
- **A swatch sets the direction of its normal map.** Upstream's plain swatch leaves the material's own setting.
- **UVs of a painted mesh** are optional. Upstream requires them.

A Python evaluation of upstream's own text agrees with the catalog in all 540 numbers of the specifications. It agrees with the recipes at 1,140 points to 2e-15.

## Requests

- **`world`:** widen the material to `material.size` words and store `material.prepared(m)`. Words 12 to 15 now hold anisotropy, diffuse roughness, fuzz weight and diffuse transmission.
- **`trace`:** read maps with `material.look` and masks with `material.maskValue`. A `vector` cannot be passed as `u64[]`, so pass the bank from `material.sealed`.
- **ARCHITECTURE.md:** add three things to the shared layouts. Word 5 of a Texture header counts its mip levels, which follow the image from large to small. A Texture with more than four channels is a sheet. The material record and the map bank are shared layouts too.
- **`noise`:** take over `periodicPerlin`, `periodicFbm`, `periodicSites`, `cellUnit` and `gabor` from `texturegen`. They port Blood's `pkg/noise/periodic.blood`.
- **`num`:** hold the conversion to 32-bit floats once. `meshio.single` and `materialswatch.narrow` both have it.
- **A shared package for hashes:** `materialswatch.sha256` could join the BLAKE3 in `seqhash`.

## Language gaps

- **The keys of a word dictionary cannot be listed.** Code that needs them keeps a second list.

  ```
  for i in 0..m.len { print(text(keyAt(m, i))) }   // m = wordMap()
  // [type_mismatch] keyAt expects a string dictionary
  ```

- **A row of `vectors(n)` cannot grow.**

  ```
  push(mut rows[2], 7)                             // [buffer_argument] push needs a named vector
  ```

- **A `vector` is not accepted where a function reads `u64[]`.** A growing list has to be copied before other code can read it, which doubles the memory of a scene's maps for a moment.

  ```
  total(v)                                         // v = vector(), fn total(a: u64[])
  // [type_mismatch] expected u64[], found vector
  ```

- **A constant takes its name from every local in the file.** A record of 188 named words blocks 188 names, among them `ior` and `wear`.

  ```
  const side = 128
  fn half(x: f64) -> f64 {
      side = x * 0.5                               // [read_only] 'side' is a constant and cannot change
      return side
  }
  ```
