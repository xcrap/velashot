# mesh

Primitives, curves, modeling tools and mesh files, in five packages: `mesh`, `spline`, `meshops`, `meshio` and `patch`. Run `./velashot test mesh spline meshops meshio patch`, which takes about 2 seconds.

## Coverage

| Upstream file | State | Notes |
| --- | --- | --- |
| geometry/mesh/mesh3d.blood | done | Meshes in `mesh`, pictures in `meshio`. A moving mesh is two meshes with the same triangles. The packed bank for Metal is not ported |
| geometry/mesh/mesh3d_primitives.blood | done | |
| geometry/mesh/mesh3d_build.blood | done | |
| geometry/mesh/mesh3d_ops.blood | done | Loft in `spline`, subdivision in `meshops` |
| geometry/mesh/transform3d.blood | done | sRGB vectors are in `color` |
| geometry/mesh/spline3d.blood | done | |
| geometry/mesh/sweep3d.blood | done | |
| geometry/mesh/ribbon3d.blood | done | |
| geometry/mesh/patch3d.blood | done | `patch`, with the points from `spline.pose`. A stored mesh takes the place of the Metal records and their seals. Upstream allows 256 of them in a frame and one writer for each; here any number can be stored |
| geometry/mesh/mesh3d_extrude.blood | done | Bevels account for the narrowest gap between holes and the outer rim, and between neighboring holes. |
| geometry/mesh/mesh3d_bevel.blood | done | |
| geometry/mesh/mesh3d_hardsurface.blood | done | |
| geometry/mesh/mesh3d_parts.blood | done | |
| geometry/mesh/quad_mesh.blood | done | |
| geometry/mesh/displace3d.blood | done | |
| geometry/mesh/decimate.blood | done | |
| geometry/mesh/kdtree3d.blood | done | |
| geometry/mesh/surface_pin.blood | done | |
| geometry/mesh/sphere_cloud3d.blood | done | `worldwide.cloud` draws them |
| geometry/mesh/point3d.blood | done elsewhere | `light.point`, see [tracer.md](tracer.md) |
| geometry/io/obj3d.blood | done | |
| geometry/io/mesh3d_io.blood | done | |
| geometry/io/glb_export.blood | done | Its test for hair guides does not apply |
| geometry/io/glb_export_png.blood | done | |
| geometry/io/gltf3d.blood | done | `_GENERATED`, the place in the material that paint came from, stays beside the mesh in its store |
| geometry/io/print_audit.blood | done | |
| geometry/io/print_export.blood | done | |

The tests carry over the checks and numbers of upstream's tests for these two folders, and of the glTF tests in `host/tests`. The tests of the Metal bank are left out. `tests/meshio.py` reads every written GLB, PNG, STL, OBJ and 3MF file again with Python's standard library. I also rendered 20 meshes at 320 by 180 with `world` and `trace` and looked at them.

## Functions

A Mesh is the `u64[]` of ARCHITECTURE.md, and an empty one has no vertices. A transform is a `u64[]` of 12 doubles: the X, Y and Z axes, then the origin. Bad settings give an empty mesh, unless noted.

### mesh

`panel`, `cyclorama`, `lathe` and `ring` return exactly what they did before.

| Functions | Purpose |
| --- | --- |
| `panelUv()`, `cycloramaUv(…)`, `cycloramaArclen(…)`, `latheUv(profile, segments)`, `ringUv(…)` | the old shapes with UVs |
| `sphere(radius, subdivisions)`, `icosphere(radius, subdivisions)`, `octahedron(radius)`, `box(size)`, `slab(size, radius, segments)`, `slabGrid(size, radius)` | `sphere(r, 4)` has 65,024 triangles |
| `disc(radius, segments)`, `cylinder(radius, height, segments, cap)`, `cone(…)`, `frustum(low, high, height, segments, cap)`, `capsule(radius, height, segments, bands)`, `torus(major, minor, around, across)`, `grid(nx, ny, width, height)` | |
| `latheProfile(profile, segments, crease, arclen, skipCaps)`, `latheFluted(profile, segments, flutes, depth)` | |
| `vertex(mut verts, p, n, u, v)`, `triangle(mut tris, a, b, c)`, `finish(verts, tris)` | build a mesh from two vectors |
| `pushQuad`, `pushQuadUv`, `pushBox`, `pushBoxAt`, `pushBoxWorldUv`, `pushBoxUnitUv`, `pushRoundedBox`, `pushRoundedBetween`, `pushDisc`, `pushTube`, `pushStrut`, `pushCable`, `pushMesh(mut verts, mut tris, m, xf)` | add a part |
| `blank(vertices, triangles, uvs, colors, tangents)`, `copy(m)`, `withUvs(m, uvs)`, `withColors(m, colors)`, `withTangents(m)`, `resection(m, uvs, colors, tangents)` | sections of a mesh |
| `position(m, i)`, `normalAt`, `uvAt`, `colorAt`, `corner(m, t, k)`, `face(m, t)`, `setPosition(mut m, i, p)`, `setNormal` | read and change |
| `join(a, b)`, `transform(mut m, xf)`, `reverse(mut m)`, `flipWinding(mut m)`, `smoothNormals(mut m)`, `sewNormals(mut m, a, b)`, `bounds(m) -> Box` | |
| `identity`, `at`, `frame`, `lookAt`, `alignY`, `compose(parent, child)`, `quaternion(v, w)`, `axisAngle`, `scaled`, `pitch`, `yaw`, `rotatedAbout`, `rolledTo`, `point(xf, p)`, `turn(xf, v)`, `turnNormal(xf, n)`, `determinant` | transforms |
| `valid(m)`, `defect(m) -> string`, `topology(m, eps) -> Topology{bad euler}`, `volume(m)`, `area(m)`, `weld(m, eps)`, `weldPoints(points, at, count, eps)`, `cellKey(x, y, z)` | checks |

### spline

A line of points is three doubles each.

| Functions | Purpose |
| --- | --- |
| `centripetal(points)`, `closed(points)` | a smooth curve through the points |
| `eval(s, u)`, `tangent(s, u)`, `length(s)`, `atLength(s, distance)`, `even(s, count)` | read it |
| `smooth(points, sigma, loop)`, `roundedRect(halfX, halfY, corner, count)`, `arch(halfW, halfH, corner, step)` | lines of points |
| `section(mut knots, center, width, depth)`, `sweep(mut verts, mut tris, knots, wide, sides, steps)`, `filament(…)` | tubes and hairs |
| `loft(rings, sides, around, along, cap)` | a skin over rings |
| `station(mut out, …)`, `ribbon(stations, Ribbon)`, `unwrap(stations, progress, Curl, mut out)` | ribbons |
| `pose(mut m, data, source, time) -> bool` | move the vertices of a mesh with a function |

### meshops

| Functions | Purpose |
| --- | --- |
| `welded(m, eps)`, `creased(m, degrees)`, `solidified(m, thickness, offset)`, `subdivided(m, passes)`, `beveled(m, width, segments, degrees)` | hard surfaces |
| `dot(mut outline, x, y)`, `roundedRect(mut outline, …)`, `triangulate(outline, mut tris)`, `extruded(outline, holes, sizes, Extrude)` | flat outlines |
| `hexNut(width, height, bore, bevel)`, `arcShell(Arc)`, `perforatedPlate(Plate, columns, rows, segments)`, `scalloped(profile, depths, Scallop)` | parts |
| `cage(points, uvs, quads, creases)`, `cageBox(size, sharpness)`, `smoothed(cage, levels)`, `cageMesh(cage, degrees)` | quads with creases |
| `displaced(m, height, Displace)`, `displaceProblem(m, height, Displace) -> string` | `height` is a Texture. A problem stops the program |
| `decimated(m, parts, Decimate)` | drops colors and tangents |
| `tree(points)`, `nearest(tree, q) -> Hit`, `nearestMany(tree, q, count, mut out)`, `within(tree, q, radius, mut out)` | nearest points |
| `pin(m, point, outward, reach) -> Pin`, `pinned(pin, open, close, time) -> Touch`, `imprint(rest, posed, pin, radius, thickness)` | things that stick to a moving surface |
| `addBall(mut items, center, radius)`, `addDroplet(…)`, `cloud(items)`, `cloudOf(balls)`, `turnBalls(mut cloud, turns)`, `ballAt(cloud, i, time)` | clouds of 19 words an item: position, radius, id, velocity 5, stretch 8, axis 9, tint 12, quaternion 15 |

### meshio

A scene is five lists that the caller owns: `meshes`, `pictures`, `finishes` and `nodes`, all `vector`, and `names`, a `stringVector`. The top of the file describes them. A reader that fails adds nothing.

| Functions | Purpose |
| --- | --- |
| `addMesh(mut meshes, m)`, `meshAt(meshes, id)`, `meshCount`, `rewind(mut list, mark)` | |
| `addSourced(mut meshes, m, source)`, `sourceAt(meshes, id)`, `paintAt(meshes, id)` | a mesh whose grain follows other points than its own. `paintAt` gives a paint for `worldwide.placePainted` and `storeWith` |
| `finish()`, `put(mut f, word, x)`, `putRgb(…)`, `bind(picture, wrapU, wrapV)`, `addFinish(mut finishes, f)`, `finishOf(finishes, id)` | a material of `finishWords` words, including per-map transforms |
| `addNode(mut nodes, mut names, mesh, finish, xf, name)`, `nodeTransform(nodes, i)`, `nameOf(nodes, names, i)` | |
| `addPicture(mut pictures, kind, width, height, data) -> Result<u64>`, `addEncoded(mut pictures, data)`, `pictureBytes(pictures, id)`, `addBm16Normal`, `addBm16Height` | kinds `rgba8`, `slope16`, `normal16`, `hdr16`, `scalar16`, and `encoded` for PNG and JPEG |
| `glb(meshes, pictures, finishes, nodes, names) -> Result<Blob>` | a GLB file with PNG pictures |
| `readGlb(data, place, mut meshes, …) -> Result<u64>`, `readGltf(doc, uri, bin, mut meshes, …)` | the default scene, or with `place` false every primitive |
| `readFiles(doc, folder, uri, bin, mut meshes, …)` | glTF with relative buffers and images under the model directory |
| `materialName(nodes, names, i)`, `nodes[i * meshio.nodeWords + meshio.nodeMaterial]` | the source material name and index. An absent material gives `""` and `mesh.none` |
| `readObj(text, mut meshes) -> Result<u64>`, `readStl(data, mut meshes)` | |
| `printing() -> Print`, `audit(m, Print) -> Result<Audit>`, `printBody(m, Print) -> Result<Body>`, `printBox(m, Print) -> Result<mesh.Box>` | check a mesh for 3D printing |
| `stl(m, Print) -> Result<Blob>`, `obj(m, Print) -> Result`, `threeMf(m, Print) -> Result<Blob>` | |
| `single(x) -> u64`, `wide(bits) -> f64`, `amount(x) -> string`, `decimal(text, start, stop) -> Number` | 32-bit floats and decimal text |

### glTF resources and materials

The viewer opens a `.gltf` with its parent directory as the resource root. Pass that directory to `meshio.readFiles` with an empty URI and byte array to resolve every resource on disk or in a data URI. Passing a URI and byte array supplies that one buffer directly. `readGltf` never opens files. GLB still uses its embedded binary chunk.

The loader supports multiple buffers, percent-encoded UTF-8 filenames, and base64 buffers and PNG or JPEG images. It rejects absolute paths, parent traversal, symbolic links within the resource tree, network URLs and out-of-range buffer views. Each resource is limited to 256 MiB and the combined buffer to 512 MiB.

The reader keeps straight `COLOR_0` alpha separately from RGB. `mesh.alphaAt` returns 1 for meshes without it. For MASK and BLEND the renderer multiplies interpolated vertex alpha by the sampled texture alpha and base color opacity before applying the cutoff or stochastic coverage. OPAQUE ignores alpha. A shared `KHR_texture_transform` can be baked into UVs. Different transforms stay with their respective maps and affect sampling and derivatives. The GLB writer retains vertex alpha, source material names and the transforms on exported maps.

### patch

A mesh whose points a function gives for every picture, with paint of its own for that picture.

| Functions | Purpose |
| --- | --- |
| `store(mut d, rest, paint, data, source, t) -> Result<u64>` | the shape at `t`, for `worldwide.instance` |
| `storeMoving(mut d, rest, paint, data, source, Shutter(open, close)) -> Result<u64>` | the shapes at both ends of the shutter, for `worldwide.moving` |
| `problem(rest, paint) -> string` | what is wrong with the mesh or its paint. At most 2,097,152 vertices and 4,194,304 triangles, as in upstream |

## Differences

- **Everything runs in `f64`.** Upstream uses `f32`. Positions differ by about 1e-7 of their size. Files hold 32-bit floats, and the print audit rounds to them as upstream does. Upstream's tests for numbers that overflow `f32` inside a formula do not apply.
- **Checks replace the packed bank.** `mesh.valid` and the writers refuse what upstream refuses when a mesh enters its bank.
- **Points near each other** are welded to the first one within reach in `mesh.weld`. The print audit uses upstream's grid.
- **A `Print.scale` of 0 means the unit's own scale.** Upstream refuses 0 and uses an absent value.
- **The nearest-point test uses other random points** than upstream's, and compares with a search through all of them.
- **Droplet tints stay doubles.** Upstream packs them into 8 bits.
- **`rewind` has no generation count**, so it cannot notice a list that was rewound and filled again.
- **File headers name Velashot** instead of Bloodshot.
- **A GLB file keeps `_GENERATED`.** Upstream reads it and does not write it.
- **As in upstream, a GLB file leaves out** tangents, motion, occlusion, sheen, specular and coat roughness maps. The reader takes all but tangents and motion.

Rendering found one bug that upstream's numbers did not: mirrored points of a sphere shared a displacement height, because of a weak hash. `cellKey` is fixed and has a test.

## Requests

- **ARCHITECTURE.md:** describe the scene lists of `meshio` and the cloud item of 19 words.

## Language gaps

- **A `Result` cannot carry a buffer.** Functions that can fail and make a mesh fill a caller's `vector`, or come with a second function that explains the problem.

  ```
  fn read() -> Result<u64[]>     // [result_type] a Result can carry text, a Blob, a number, a bool, an enum or a struct
  ```

- **No parsing of decimals, and no short form when printing.** `meshio.decimal` and `meshio.amount` do both.

  ```
  x = f64("1.5")                 // [type_mismatch] Cannot convert string to f64
  print(text(0.1))               // prints 0.10000000000000001
  ```

- **No loop over a literal list.**

  ```
  for x in [1, 2, 4] { }         // [invalid_loop] Expected an array name or a start..end range
  ```

- **A field cannot be read from an unnamed value.** Tests and checks need a name for every step.

  ```
  r.value.x                      // [nested_field] assign 'r.value' to a local before using its 'x'
  f().len                        // [syntax_error] Vela reads .len from a named value. Assign the part before it to a local first
  ```
