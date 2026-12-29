# cloth

Cloth, soft bodies and rods (`xpbd`), and cloth whose stretch, bending and contacts are solved together (`avbd`). Run `./velashot test xpbd avbd`, then `xpbdforce xpbdcontact xpbdself xpbdsolver`, `xpbdtear xpbdtailor xpbdcodec`, `avbdself avbdsolver avbddrape avbdcodec`.

A world is one `vector` that you own. A copy of the vector is a copy of the simulation. Units are SI and Y points up. The same inputs give the same bits on every run, and a saved world goes on with the same bits.

## Coverage

| Upstream file | State | Notes |
| --- | --- | --- |
| sim/xpbd/types.blood | done | `xpbd` |
| sim/xpbd/builders.blood | done | `xpbd` |
| sim/xpbd/weave.blood | done | `xpbd.addCloth` uses it for a mesh with UVs |
| sim/xpbd/world.blood | done | storage and meshes in `xpbd`, stepping in `xpbdsolver` |
| sim/xpbd/constraints.blood | done | `xpbdforce` |
| sim/xpbd/aero.blood | done | `xpbdforce` |
| sim/xpbd/lra.blood | done | `xpbdforce` |
| sim/xpbd/collision_sdf.blood, collision.blood | done | `xpbdcontact` |
| sim/xpbd/self_collision.blood, self_collision_edge.blood | done | `xpbdself` |
| sim/xpbd/fray.blood | done | `xpbdtear`, with the tearing half of `world.blood` |
| sim/xpbd/tailoring.blood | done | `xpbdtailor` |
| sim/xpbd/wrinkles.blood | done | `xpbdwrinkle` |
| sim/xpbd/groom_rod.blood | partial | `xpbdgroom` makes the knots of a guide. Appending them to a groom, and refusing a bad guide handle, are missing because the groom belongs to the tracer |
| sim/xpbd/codec.blood | done | `xpbdcodec`, with its own byte format |
| sim/avbd/types.blood | done | `avbd` |
| sim/avbd/builders.blood | done | `avbd` |
| sim/avbd/cst.blood | done | `avbdforce` |
| sim/avbd/contact.blood | done | `avbdcontact` |
| sim/avbd/self_contact.blood | done | `avbdself` |
| sim/avbd/solver.blood | done | `avbdsolver`, with air and deformation damping in `avbdforce` |
| sim/avbd/codec.blood | done | `avbdcodec`, with its own byte format |

Upstream's numeric tests are ported with upstream's scenes and tolerances. These are left out:

- **Allocation tests.** Vela cannot count allocations.
- **Groom tests.** The one that refuses a bad guide handle needs a groom.
- **External namespace test.** It checks that Blood callers can write struct literals.

One test is not from upstream. A sheet on a moving floor goes as far as Coulomb friction says, to 0.1 mm in 184 mm.

`xpbdgauge` and `avbdgauge` hold the measurements that the tests share. They have no test of their own.

## Functions

### xpbd, xpbdsolver

```vela
xpbd.world(mut w)                              // 12 substeps, 1 iteration, self-collision on
xpbd.tune(mut w, field, value)                 // DAMPING AIR_DENSITY SELF_FRICTION SPEED_LIMIT
xpbd.count(mut w, field, value)                // SUBSTEPS ITERATIONS SELF_COLLISION TEAR_BUDGET SEED
xpbd.gravity(mut w, g)   wind(mut w, velocity, gust, hz, scale)

xpbd.cloth(name) -> u64[]                      // chiffon silk velvet wool linen denim canvas leather rubber plain
xpbd.with(material, field, value) -> u64[]     // DENSITY THICKNESS STRETCH SHEAR BEND ... CLOTH_FRICTION
xpbd.soft(name) -> SoftMaterial                // jelly foam flesh rubber plain
xpbd.cord() -> RodMaterial

Grid(x, y, z, width, depth, cols, rows)   Quat(x, y, z, w)   Body(id, first, count)
xpbd.addGrid(mut w, grid, material) -> Body    addGridAt(mut w, grid, turn, speed, material) -> Body
xpbd.addCloth(mut w, mesh, material) -> Body   // the UVs of the mesh carry the threads
xpbd.addSoftBox(mut w, center, size, cells, material) -> Body   addRod(mut w, points, material) -> Body

xpbd.box(x, y, z) sphere(r) cylinder(r, half) capsule(r, half) plane(normal, offset) -> u64[]
xpbd.addCollider(mut w, solid, at, friction, staticFriction) -> u64
xpbd.moveCollider(mut w, slot, at, turn, velocity, spin)   bounce(mut w, slot, restitution)
xpbd.pin(mut w, vertex) pinTo(mut w, vertex, target) unpin(mut w, vertex)
xpbd.position(w, vertex) velocity(w, vertex) -> vec.V3   setVelocity(mut w, vertex, v)

xpbdsolver.step(mut w, dt)
xpbd.real(w, xpbd.MAX_STRAIN)                  // also MAX_SPEED TIME; w[xpbd.SOLID_CONTACTS] SELF_CONTACTS STEP_TEARS
xpbd.mesh(w, body) -> u64[]                    // a Mesh with normals and UVs
xpbdsolver.stepShutter(mut w, body, dt, fraction) -> u64[]     // points when the shutter closes
xpbdsolver.shutterPoints(w, body, dt) -> u64[]                 xpbd.rodPoints(w, body) -> u64[]
```

### avbd, avbdsolver

```vela
avbd.world(mut w)                              // 8 substeps, 8 iterations, self-collision off
avbd.tune(mut w, field, value)                 // DEFORM_DAMPING FRICTION_SHARE ALPHA BETA GAMMA CHEBYSHEV
Weave(weft, poisson, lock, lockStiffness, compression, hem, hemMass, hemBend)   avbd.weave() -> Weave
avbd.addGrid(mut w, grid, material, weave) -> Body
avbd.addGridAt(mut w, grid, turn, speed, material, weave) -> Body    // addEvenSheet takes the same
avbd.addCloth(mut w, mesh, speed, material, weave) -> Body
avbdsolver.step(mut w, dt)
```

An `avbd` world is an `xpbd` world with more lists. Settings, materials, colliders, pins, positions, `xpbd.mesh` and `xpbdgauge` come from `xpbd`. It holds only cloth added with `avbd`, and stops the program otherwise. As upstream, its air is still, its cloth does not tear and its contacts do not bounce.

### Finishing, tearing, saving

```vela
xpbdtailor.shell(mesh, Tailor(thickness, hem, hemThickness, rim)) -> u64[]   // closed cloth; plain(thickness)
xpbdtailor.weighHem(mut w, body, width, mass, bend)      avbd.weighHem takes the same
xpbdtailor.evenSheet(grid, turn) -> u64[]                addEvenSheet(mut w, grid, turn, speed, material) -> Body
xpbdwrinkle.folds(nu, nv, width, length, Spec(wavelength, slack, limit, seed)) -> u64[]
xpbdwrinkle.fold(waves, index, at, normal, du, dv) -> Fold
xpbdtear.sides(w) -> u64    side(w, i) -> Side           frayMesh(w, fray, strands) -> u64[]
xpbdgroom.guide(w, body, spread, normal, shutter) -> u64[]    // 20 doubles for each knot
xpbdcodec.encode(w) -> u8[]   decode(data, mut w) -> string   // also avbdcodec; "" or the reason
```

`xpbdgauge` measures energy, momentum, spin, volume, strain, depth and crossings. `avbdgauge` measures the depth of the cloth's skin and the gap between layers.

## Speed

Upstream states no times for cloth. These are the two largest grids of its tests, 32 by 32 and 61 by 61, and the 64 by 64 its guide recommends settings for. Each is a mean over frames 21 to 60 at 60 frames a second, on one core of an M4 Pro, in processor time. The 61 by 61 sheet hangs from one edge. The others are velvet falling on a ball and a floor.

| Solver | Grid | Substeps, iterations | ms per frame | with self-collision |
| --- | --- | --- | --- | --- |
| `xpbd` | 32 by 32 | 12, 1 | 21 | 46 |
| `xpbd` | 61 by 61 | 60, 1 | 344 | not measured |
| `xpbd` | 64 by 64 | 20, 1 | 146 | 450 |
| `avbd` | 32 by 32 | 8, 4 | 50 | 102 |
| `avbd` | 64 by 64 | 8, 4 | 230 | 587 |

## Differences

- **Doubles in `xpbd`.** Upstream keeps positions in `f32` with a correction term for the lost digits. Doubles need no such term, so it is gone. Overlaps under 0.2 µm still count as rounding, as upstream has them. Paths of single vertices differ from upstream after the first contact. The measured strains, angles, slides and depths meet upstream's tolerances.
- **Doubles in `avbd`.** Upstream already solves in `f64`. Only contact weights, separations, friction and cells are `f32` there, so resting contacts differ in the last digits.
- **Saved worlds.** The files hold doubles and start with `VSXPBD01` and `VSAVBD01`. Neither program reads the other's. A bad file gives a reason and an empty world.
- **Bad settings.** A setting out of range is clamped as upstream does. An unknown fabric name or field stops the program.
- **Hem in `avbd`.** Upstream has an optional record. Here a width of 0 means no hem.
- **Random numbers.** Tearing and fraying use `random.word`, upstream's splitmix.

## Requests

- **tracer or groom owner:** a function that appends the knots of `xpbdgroom.guide` to a groom and checks the handle.
- **world:** a placement with a second set of points, so that `xpbdsolver.stepShutter` can blur moving cloth.
- **ARCHITECTURE.md:** list the packages above and the rule that a world is one vector.

## Language gaps

These are not in `LANGUAGE_GAPS.md`.

```vela
total(v)                                 // v = vector(), fn total(a: u64[]): [type_mismatch] expected u64[], found vector
t = [-1, 0, 1]                           // [type_mismatch] expected u64, found i64
fn push(mut w: vector, i: u64) -> u64    // [reserved] 'push' is a built-in function
```

- **No growing lists inside a buffer.** A world needs about 30 lists that grow. Each is a start, a count and a capacity in the header, and moves to the end when it is full. Offsets read before an append can be stale after it, and nothing warns about that.
- **No small matrix that a function can add to.** Each vertex step sums a slope and a symmetric matrix, nine numbers. A struct holds eight and cannot be a `mut` parameter, so the sum lives in the header of the world.
- **Hot loops are written out by hand.** The force loops of `avbdforce` and `xpbdforce` repeat vector sums as scalars, because small `f64` functions are not inlined (item 9 of the list).
