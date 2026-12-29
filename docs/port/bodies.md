# bodies

Rigid bodies, crumpling metal, draped sheets, fracture and drops landing in a film of liquid.

`./velashot test NAME...` starts every named test at once, so give it two names at a time:

```text
rigid rigidccd rigidshape rigidmarks deform deformdrape deformsplash deformlanding
fracture fracturecleave fractureglue fracturespall fractureshell fracturecraze fracturechip
fracturestone fractureflight fracturehalves fractureceramic
```

All 19 pass. The slowest are `fracturespall` with 3.4 s and `deformsplash` with 1.6 s of processor time. Every other one takes less than a second.

## Coverage

| Upstream file | State | Notes |
| --- | --- | --- |
| sim/rigid/math.blood | done | `rigidmath` |
| sim/rigid/types.blood | done | `rigidbase` |
| sim/rigid/broadphase.blood | done | `rigidbase` and `rigidcontact` |
| sim/rigid/convex_hull.blood | done | `rigidhull` |
| sim/rigid/collide_shapes, collide_obb, collide_convex | done | `rigidcontact` |
| sim/rigid/collide_gjk.blood | done | `rigidgjk` |
| sim/rigid/solver.blood | done | `rigidsolver` |
| sim/rigid/ccd.blood, ccd_seam.blood | done | `rigidccd`, with the queries in `rigidcast` |
| sim/rigid/joints.blood | done | `rigidjoint` |
| sim/rigid/glue_graph.blood | done | Bonds in `rigidjoint` and `rigidsolver`, spawning in `fractureglue` |
| sim/rigid/vehicle.blood | done | `rigidvehicle` |
| sim/rigid/world.blood | done | `rigid` |
| sim/collider.blood | partial | `rigidshape`. The adapters to the MPM and liquid solvers are missing. There is no `mpm` package, and `liquid` was still being written |
| sim/drape3d.blood | done | `deformdrape` |
| sim/surface_marks.blood | done | `rigidmarks` |
| sim/film_window.blood | done | In `fluidplate` by the fluids port. The part for a landing is in `deformlanding` |
| sim/terrain_light.blood | not started | Metal shader text and a record of three numbers. The text calls functions of `sim/river` |
| sim/deform/cage.blood, mesh.blood | done | `deform` |
| sim/fracture/voronoi_solid, voronoi_solid_poly | done | `fracture`, with the clipper in `rigidpoly` |
| sim/fracture/voronoi_shell, voronoi_shell_seeds | done | `fractureshell` |
| sim/fracture/cleave3d.blood | done | `fracturecleave` |
| sim/fracture/spall, spall_planes, spall_flakes | done | `fracturespall` |
| sim/fracture/glass_craze.blood | done | `fracturecraze` |
| sim/fracture/fractured_panel, shell3d, splinter3d | done | `fracturechip` |
| sim/fracture/stone3d.blood | done | `fracturestone` |
| sim/fracture/tumble3d, fracture3d | done | `fractureflight` |
| sim/fracture/hemispheres.blood | done | `fracturehalves` |
| sim/fracture/ceramic, cleave | done | `fractureceramic`. It returns parts and leaves drawing to the film |
| sim/fracture/talus.blood | not started | Metal shader text that calls `lattice` and other functions of `sim/river` |
| sim/impact/impact_grid, impact_pressure, impact_rim | done | `deformsplash` |
| sim/impact/impact_film, impact_skin, impact_checkpoint | done | `deformlanding` |

Upstream's tests for these files are ported with their own numbers and tolerances, with these exceptions:

- **Allocations.** Upstream asserts that a warm world allocates nothing. Vela cannot measure that. The scene of that test runs and must repeat bit for bit.
- **Liquid and MPM colliders.** Their half of the adapter test needs the missing adapters.
- **Thin wedge in `spall`.** It checks 20,000 places on each half instead of 40,000, to save time.

Upstream has no test for `stone3d`, `ceramic` and `cleave`. Theirs are my own: closed pieces, volumes and repeats.

## Results

**Determinism.** Every test but `rigidshape`, which only measures distances, runs at least one of its scenes twice and compares every bit. The full world of the shattering pillar and the markers of the splash also gave the same SHA-256 in two separate processes. The other scenes were compared only inside one process.

**Pieces.** Every piece below has no open or doubled edge.

| Pieces | Volume against the source |
| --- | --- |
| `fracture`, 30 and 100 shards, flat cuts | within 3.4e-16 |
| `fracture`, rough cuts | within 5.5e-5. Upstream allows 0.001 |
| `fractureshell`, dome of 36 shards | area within 1e-9. Area times thickness is within 1.9 % of the mesh volume, because the dome is curved |
| `fracturechip`, panel of 36 chips | within 1e-9 |
| `fracturechip`, splintered ball | 0.596168 against 0.596135 |
| `fractureceramic`, 221 chips | 0.608606 against 0.608603 |

**Time.** Upstream has no benchmark scenes for these solvers, so these are scenes from its tests. Processor time on one core of a machine that was also running other work:

| Scene | Milliseconds per step |
| --- | --- |
| 17 mixed bodies, 2 substeps in 1/60 s | 0.18 |
| Tower of 20 boxes that may not sleep, 4 substeps in 1/60 s | 0.58 |
| Two vehicles colliding, 1/60 s | 0.02 |
| Glued pillar of 24 shards hit by a ball, 4 substeps in 1/60 s | 1.0 |
| Splash of two drops, 44 x 44 x 21 cells, one interval of 0.125 | 19 |

The splash takes as many substeps as its speed demands.

**Pictures.** `.build/bodies-pillar.png` shows a glued pillar of 48 shards 0.22 s after a steel ball was thrown at it. `.build/bodies-splash.png` shows a crown with fingers that joins the film around it, and a crumpled panel behind it. The square facets of the panel are the cells of its cage, which upstream also interpolates linearly.

## Functions

Settings are `u64[]` or words of the world, as doubles written with `floatBits` unless the constant says otherwise. A function that returns a `string` returns what is wrong, or `""`.

### rigid

```vela
w = vector()
rigid.start(mut w)
rigid.tune(mut w, rigidbase.SUBSTEP_HZ, 240.0)     // every setting is a double
rigid.gravity(mut w, g)
rigid.plane(mut w, normal, offset, surface)        ground(mut w, mesh, surface)   field(…)
b = rigid.body(mut w, pos, turn, mass)             fixed(mut w, pos, turn)
rigid.box(mut w, b, half, surface)                 sphere capsule   hull(mut w, b, shareHull(mut w, h), surface)
rigid.place(mut w, collider, offset, turn)         feel(mut w, collider, friction, bounce)
rigid.throw(mut w, b, velocity, spin)              impulse damping gravityScale inertia canSleep sleep group ignore
rigid.weld ball hinge slider sixDof                ranges free limits jointFriction breakPush breakTurn yieldTurn jointState
v = rigid.vehicle(mut w, chassis, drive, brake)    wheel tuneWheel steerable holdWheel axle drive driveAt wheelSample
rigid.step(mut w, dt)                              position rotation velocity spin transform energy
rigid.contacts(w) contact(w, i)                    breaks breakEvent glueBreaks glueBreak
track = rigid.bake(mut w, seconds, rate)           trackPosition trackRotation trackTransform trackVelocity trackSpin trackWheel
```

`Surface { Asphalt Sand Gravel Steel Dirt Concrete Rubber Glass }` is in `rigidbase`. `rigidhull.fromMesh(m)` and `rigidhull.box(half)` make hulls.

### rigidshape, rigidmarks

```vela
rigidshape.plane sphere box capsule cylinder field -> shape    contact(mut s, friction, staticFriction, bounce)
rigidshape.near(s, fields, point, t) -> Near{d x y z}          distance(s, p)   hash(s, mut h)
rigidshape.addTo(mut world, body, s, surface)   addGround      addToCloth(mut clothWorld, s)   forCloth(s)
rigidmarks.start(mut m, lowX, lowZ, highX, highZ)              stroke(…) addWheels(mut m, track) addContacts(mut m, w, mut clods)
rigidmarks.maps(m, t) -> sheet    ruts(m, t)   rutAt rutVolume dig    clodsUpTo(clods, t, mut out)
```

### deform, deformdrape

```vela
deform.cage(mut c, low, high, nx, ny, nz, yields, stiffness)   tune zone
deform.impact(mut c, point, dir, impulse, radius, slip, surface) -> bool
deform.record(mut c, t)   addContacts(mut c, body, track, world, radius)
state = deform.sample(c, t)   samplePoint(c, state, p, mut out)
out = deform.bend(c, state, mesh, deform.options(), mut damage)   mask(out, damage, width, height)
deformdrape.settings(columns, Edge)   point pin over around ease   drape(mut mesh, settings, guides) -> Fault
```

### fracture and its bonds

```vela
fracturecleave.box(mut solid, size)   prism   clip clipTagged append appendMasked appendPainted
o = fracture.options(count, seed)     aim(mut o, point, radius, bias)
fracture.shatter(mut f, solid, o)     breakAt(mut f, solid, points, o)
fracture.meshOf(f, i) hullOf(f, i) part(f, i, inner) place(f, i, CENTER) value(f, i, VOLUME) pair(f, i)
fractureglue.spawn(mut g, mut world, f, origin, anchors, fractureglue.options())   join(…)
fractureglue.body(g, i) anchored intact broken loose(g, w, mut out)
fracturespall.all(f, fracturespall.options(), workers, mut out)   shard(…)   problem(o)   meshOf surfaceOf
```

Meshes and hulls are centred on the shard, so a body's transform places them.

### Shells, chips and stones

```vela
fractureshell.even(mesh, count, seed, mut seeds)   around web settle
fractureshell.shatter(mut f, mesh, seeds, options())   split joined   launch(f, list, flight(), mut thrown)   pose(thrown, i, t)
fracturechip.panel(mut f, w, h, thickness, columns, rows, seed)   fan(mut f, Fan, seed)   ball(mut f, count, thickness, twist)
fracturechip.splinter(mut f, mesh, sites, depth)   faceOf bodyOf whole support
fracturestone.stone(mut verts, mut tris, options(center, radii, seed))
fracturecraze.impact(mut impacts, u, v, radius, strength, hole, core)   bake(w, h, impacts, options(Mode)) -> sheet of 9 channels
```

### Flight and ceramic

```vela
fractureflight.body(mut bodies, center, half, velocity, spin, turn, release)   bin(low, high)   support(mut hulls, i, mesh, pivot)
fractureflight.toss(mut track, mut hits, bin, bodies, hulls, duration) -> string   poseAt(track, piece, t)
fractureflight.load(mut recording, bytes) -> string   recordedMesh recorded
fracturehalves.release(pose, topVelocity, baseVelocity)   impulse expand   step(mut s, dt, Bed)   stepOn   pose(s, top)
fractureceramic.crush(mut chips, mut track, mut hits) -> hulls   mountChip clearance follow inlay dust sliver
fractureceramic.parts(pose, shell, mut out)   finish(Finish) glaze(mut maps) glazeSheet
```

### deformsplash, deformlanding

```vela
o = deformsplash.options(corner, pitch, side, levels, gravity)     problem(o)   t = tank(o)
deformsplash.film(mut t, mut markers, depth)   drop(…) ligament(…) -> string   volume(t, markers)
deformsplash.advance(mut t, mut markers, interval) -> string       breakRim(…) -> string
o = deformlanding.tankOver(plate, place, across, refine, levels, gravity)
link = deformlanding.begin(mut t, mut markers, plate, waves)       couple(link, t, markers, plate, mut waves)
deformlanding.surface(t, markers, film, platePitch) -> bundle      // film = fluidplate.waves(waves, plate)
deformlanding.finish(link, t, markers, mut plate, mut waves)
deformlanding.recipe(…) keyOf(recipe) save(…) -> u8[]   restore(…) -> bool
```

Read the bundle with `fluidsurface.surface` and `fluidsurface.velocities`.

## Differences

**Doubles.** Everything runs in `f64` where upstream uses `f32`. Paths of bodies, breaks and markers therefore differ from upstream in detail, and chaotic scenes drift apart. The pillar breaks 86 of 90 bonds here. I did not run upstream to compare. Volumes and momentum are kept closer than upstream's tolerances ask. Voronoi sites are not rounded to `f32`.

**Deliberate change.**

- `fractureshell`: a strongly bent cut can hide a corner from the middle of a shard. Upstream skips that triangle and leaves a hole. Here the outline is cut into ears, so the shard stays closed.

**Different shape, same behaviour.**

- `rigid`: contact events stay in the world and not in the track. `deform.addContacts` and `rigidmarks.addContacts` take the world. A joint to the static world uses a ground body.
- `rigid`: the test of two boxes uses dot products of their axes.
- `fracturecleave` shares its clipper with `fracture`. A face in the plane of a cut is replaced by the cap, and a solid wholly outside becomes empty.
- `fracturecraze` and `rigidmarks` return one sheet with all channels where upstream returns several maps.
- `fracturespall` works in forked processes that pass results through `/tmp/velashot-spall-…` and remove those files. The number of workers does not change the result.
- `fracturechip` returns meshes, and `fractureceramic` returns parts, where upstream writes into a scene.
- `fractureflight.load` leaves the recording empty when a file is bad.
- `deformdrape` does not need UVs.
- `deformlanding` saves doubles under its own file mark. It cannot read upstream's checkpoints. It uses an icosphere for flying drops.

**Upstream limits that remain.** A splash has 8 to 288 cells across, 6 to 144 levels, 4,000,000 cells in all and 2,048 substeps in one call. A checkpoint is at most 128 MiB.

## Requests

- **fluids.** When `liquid` is finished, add the adapter from a `rigidshape` shape to a liquid solid, or tell this port that the solid's layout is final. A capsule and a field have no counterpart there upstream.
- **mpm.** The same for its colliders.
- **river.** `terrain_light.blood` and `talus.blood` are shaders for its terrain. They belong with that port.
- **velashot.** `test` could run two tests at a time, as PORT.md asks. It now starts all of them at once.

## Language gaps

Fields of a call result need a local first:

```vela
print(text(p().x))    // [syntax_error] Vela reads .x from a named value. Assign the part before it to a local first
```

A name that both branches assign does not exist after them, so it needs a value before:

```vela
if a == 1 { b = 2 } else { b = 3 }
print(text(b))        // [unknown_name] undefined name 'b'
```

`contains` does not take a `wordMap`. `hasKey` does, but the message does not say so:

```vela
contains(w, 3)        // [buffer_copy] buffers cannot be copied, pass a loan or move an owner
```

`text` does not take a `bool`:

```vela
text(1 == 1)          // [type_mismatch] text requires a number, found bool
```
