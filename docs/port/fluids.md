# fluids

Seas, ripples and rivulets, splashes and films, a particle liquid solver, and rivers that flood a rocky map. Run `./velashot test` with these names, which takes about 11 seconds, and 14 more for `liquidcalm`:

```
fluid fluidcache fluidfilm fluidplate fluidshell fluidskin fluidspill fluidsurface fluidweb fluidwet fluidwhite
liquid liquidcalm liquidgrid liquidpressure liquidshape liquidsheet liquidsolid liquidsolver liquidsystem liquidtension liquidviscosity
river riverair riverflood riverlight riveroptics riverrapids riverrock riverstone riverview
wave wavecoast wavefoam wavelean waveoptics waveripple waverivulet wavespray waveview
```

## Coverage

| Upstream file | State | Notes |
| --- | --- | --- |
| sim/waves/ocean_fft.blood | done | `wave` |
| sim/waves/ocean_capillary.blood | done | `wave` |
| sim/waves/ocean_bake.blood | done | `wave.bake`, `wave.maps` |
| sim/waves/ocean_foam.blood | done | `wavefoam` |
| sim/waves/ocean_lean.blood | done | `wavelean` |
| sim/waves/ocean_coast.blood | done | `wavecoast` |
| sim/waves/ocean_optics.blood | done | `waveoptics` |
| sim/waves/ocean_view.blood | done | `waveview` |
| sim/waves/ocean_spray.blood | done | `wavespray` |
| sim/waves/iwave.blood | done | `waveripple` |
| sim/waves/rivulet.blood | done | `waverivulet`. The contact angle of a single drop is dropped |
| sim/waves/rivulet_bake.blood | done | `waverivulet.maps`, `waverivulet.solids` |
| sim/waves/*_tests.blood (7 files) | done | Tests of the same packages |
| sim/fluid/liquid_presets.blood | done | `fluid` |
| sim/fluid/surface_kernel.blood | done | Index in `fluid`, the rest in `fluidsurface` |
| sim/fluid/surface_aniso.blood | done | `fluidsurface`, on the marching cubes of `sdf` |
| sim/fluid/surface_filter.blood | done | `fluidsurface` |
| sim/fluid/whitewater.blood | done | `fluidwhite` |
| sim/fluid/whitewater_step.blood | done | `fluidwhite` |
| sim/fluid/wetmap.blood | done | `fluidwet` |
| sim/fluid/liquid_skin.blood | done | `fluidskin` |
| sim/fluid/liquid_polish.blood | done | `fluidskin` |
| sim/fluid/liquid_web.blood | done | `fluidweb` |
| sim/fluid/spill3d.blood | done | `fluidspill` |
| sim/fluid/wet_film.blood | done | `fluidfilm` |
| sim/fluid/wet_plate.blood | done | `fluidplate` |
| sim/fluid/wake3d.blood | done | `fluidplate` |
| sim/fluid/wave_patch.blood | done | `fluidplate` |
| sim/film_window.blood | done | `fluidplate.window` |
| sim/fluid/wet_shell.blood | done | `fluidshell` |
| sim/fluid/sim_cache.blood | done | `fluidcache`, with the same file format |
| sim/fluid/*_tests.blood (2 files) | done | Tests of the same packages, without the tests that count allocations |
| sim/liquid/types.blood | done | `liquid` |
| sim/liquid/boundary.blood | done | Shapes in `liquid`, the solver's part in `liquidsolid` |
| sim/liquid/grid.blood | done | `liquidgrid`, its step in `liquidsolver` |
| sim/liquid/pressure.blood | done | `liquidpressure` |
| sim/liquid/pressure_pcg.blood | done | `liquidpressure` |
| sim/liquid/tension.blood | done | `liquidtension` |
| sim/liquid/viscosity.blood | done | `liquidviscosity`, its linear system in `liquidsystem` |
| sim/liquid/sheets.blood | done | `liquidsheet` |
| sim/liquid/*_tests.blood (3 files) | done | Tests of the same packages, without the tests that count allocations |
| sim/collider.blood, liquid half | done | `liquidshape`. The MPM half is in `mpmshape` |
| sim/river/flow_field.blood | done | `river` |
| sim/river/hydraulics.blood | done | `riverflood` |
| sim/river/river_transport.blood | done | Foam in `riverflood`, parcels in `riveroptics` |
| sim/river/rapids.blood | done | `riverrapids` |
| sim/river/river_optics.blood | done | `riveroptics` |
| sim/river/river_optics_msl.blood | done | `riveroptics` |
| sim/river/watershed.blood | done | `riverview`, with its weather tables in `riverlight` |
| sim/river/watershed_msl.blood | done | `river`, `riverrock`, `riverair`, `riverview` |
| sim/terrain_light.blood | done | `riverlight`, its spray and mist in `riverair` |
| scene/camera/survey.blood | done | `riverview`, because only rivers use this lens |
| sim/fracture/talus.blood | done | `riverstone`, its color in `riveroptics.stone` |

The arrival test of `host/tests/gpu_flood_tests.blood` and its still-water and stone tests are ported too. `tools/flow.blood` and `tools/flow_strip.blood` are command-line tools outside this package. `riverview.gauge`, `surface`, `heights` and `arrival` return the numbers that the first one writes to a PNG.

### How it was checked

- `waves`, `fluid` and `liquid` run the numbers of upstream's own tests: the dispersion relation, still water, volume, hydrostatic pressure, divergence, Poiseuille flow, a falling sphere, contact angles and repeatable results.
- Upstream tests the river with the flood tests above and nothing else. For the rest, the tests compare with independent answers: Snell, Brewster and the area of the GGX lobe, a flat map and a wall for the light, a vertical ray against the cover plane for the stones, and the projection of `flow_strip` for the lens.
- **Nothing was compared with a picture or a dump from upstream**, because its programs may not be run here. For the look of the river, only these tests and one picture speak.
- Three pictures were drawn and looked at: `.build/fluids/ocean.png` and `.build/fluids/splash.png` through `world` and `trace` at 320x180 with 8 samples, and `.build/fluids/river.png` through `riverview`.

## Functions

Buffers are `u64[]` with doubles written by `floatBits`. Units are SI and y points up, unless a line says otherwise. `options()` returns upstream's defaults. The constants of the same package name the words. `problem(...)` returns the first fault, or `""`. Functions that take `workers` give the same bits for any number of them.

### Seas

| Function | Returns |
| --- | --- |
| `wave.config()`, `wave.standard()`, `wave.cascade(length, low, high, chop)`, `wave.tiles(lengths)` | settings and lists of wave bands |
| `wave.ocean(c)`, `wave.oceanOf(c, list)` | a sea |
| `wave.evaluate(sea, t, limit)` | the sea at a time, without waves shorter than `limit` |
| `wave.sample(now, x, z)` | displacement, normal and folding at a point |
| `wave.significantHeight(sea)`, `wave.dispersion(k, g, tension, density, deep)` | numbers to check a sea |
| `wave.patch()`, `wave.bake(sea, t, patch, mut foam)`, `wave.maps(sea, t, patch)` | a Mesh and its Texture |
| `wavefoam.options()`, `folds(sea, t, o, dt, count)`, `breaking(...)`, `aged(...)`, `lace(o, windAngle)`, `laid(...)` | whitecaps and old foam |
| `wavelean.pyramid(now)`, `gather(p, x, z, ax, az, least, most, mut s)`, `normal(s)`, `roughness(s, ripples)` | slopes under a footprint |
| `wavecoast.options()`, `coast(bed, o)`, `sample(c, x, z)`, `moment(sea, c, t, height)`, `surf(c, m, wx, wy, wz)`, `mist(sea, t, c, o)` | shore, surf and its mist |
| `waveoptics.options()`, `solver(o, now, height)`, `surface(s, x, z)`, `trace(s, pos, n, eye, wide, aeration, coast)` | light from inside the water |
| `waveview.camera()`, `bake(sea, t, v, foam, optics, coast, workers)`, then `surface(b)`, `maps(b)`, `closing(b)` | the sea for one camera |
| `wavespray.options()`, `spray(sea, t, o)` | a Cloud |
| `waveripple.options()`, `field(o)`, `drop(mut f, x, z, radius, height)`, `wake(...)`, `setDisc(...)`, `step(mut f, dt)`, `height(f, x, z)`, `surface(f)` | ripples that react to walls |
| `waverivulet.options()`, `pane(o)`, `add(mut s, x, y, radius)`, `step(mut s, dt)`, `maps(s)`, `solids(s, rings, segments)` | drops on glass |

### Splashes and films

| Function | Returns |
| --- | --- |
| `fluid.add(mut list, p, v, radius)`, `fluid.particles(list)` | a Cloud |
| `fluid.index(c, cell)`, `first(h, x, y, z)`, `after(h, one, x, y, z)` | neighbors |
| `fluid.preset(kind)`, `capillaryLength(p, gravity)`, `look(p)` | constants and material of eight liquids |
| `fluidsurface.options()`, `build(c, o, workers)`, then `surface(b)`, `velocities(b)`, `droplets(b)` | a closed Mesh around particles |
| `fluidsurface.smooth(mut m, passes, inward, outward)`, `meniscusOf(capillary, angle)`, `meniscus(mut m, data, wall, o)` | filters for it |
| `fluidwhite.options()`, `calm(o)`, `step(mut s, c, dt)`, `stepSurface(mut s, c, data, field, band, dt)`, `cloud(s, kind, shutter)`, `foamMap(...)` | spray, foam and bubbles |
| `fluidwet.options()`, `dry(o)`, `stamp(mut w, u, v, radius, amount)`, `splash(mut w, c, quad)`, `step(mut w, dt)`, `sample(w, u, v)`, `picture(w)` | a wet map |
| `fluidskin.add(mut list, p, radius, v, kind, landed, age)`, `markers(list)`, `between(early, late, span, at)`, `skin(c, cell, thin)`, `posed(b, dt, floor)` | a skin around markers, z up |
| `fluidweb.web(width, height, volume)`, `sample(mut flow, p, v, age, left, flaw)`, `step(mut w, flow, dt, mut out)`, `skin(w)` | a sheet that tears |
| `fluidspill.parcel(mut list, p, v, radius, birth, spray)`, `spill(from, to, g, viscosity, list)`, `step(mut s, balls)`, `skin(s, time, cell)`, `landing(s, i)` | a spill in a box |
| `fluidfilm.film(low, high, side, pitch)`, `receive(mut f, point, velocity, r)`, `drain(mut f, dt, viscosity)`, `surface(f)` | what it leaves on a wall |
| `fluidplate.plate(n, step)`, `drop(mut list, contact, velocity, radius, time)`, `deposit(mut p, drops, time)`, `level(p, at)`, `surface(p)` | puddles |
| `fluidplate.wake(p, quick, decay)`, `impact(mut w, contact, velocity, radius, age)`, `advance(mut w, p, dt)`, `waves(w, p)` | waves on them |
| `fluidplate.window(p, at, across, refine)`, `bed(w)`, `impactIn(...)`, `advanceIn(...)`, `resolve(w, under, fine, m)` | a finer part of them |
| `fluidshell.shell(gravity, spacing, most)`, `feed(mut s, at, velocity)`, `step(mut s, dt)`, `rivulet(s, outlet)` | a film on a ball |
| `fluidcache.has(folder, recipe, frame)`, `save(folder, recipe, frame, words)`, `load(folder, recipe, frame)` | frames on disk |

### Particle liquid

A world is one `vector`, so a copy of it is a copy of the simulation.

```
o = liquid.options()
liquid.size(mut o, 48, 40, 48, 0.002)
w = vector()
liquid.world(mut w, o)
liquid.addBox(mut w, low, high, speed)
liquidsolver.step(mut w, 1.0 / 120.0)
c = liquid.cloud(w, radius)               // for fluidsurface.build
g = liquid.levels(w)                      // a Grid of distances
```

| Function | Returns |
| --- | --- |
| `liquid.preset(mut o, kind)`, `carreau(...)`, `casson(...)`, `blood(mut o)` | the liquid |
| `liquid.addBox`, `addBall`, `addCylinder`, `pour`, `addParticle` | liquid in the world |
| `liquid.ball(radius)`, `box(half)`, `cylinder(radius, half)`, `cup(inner, wall, height, thick)`, `plane(normal, offset)`, `field(grid)` | a solid |
| `liquid.place`, `turn`, `moving`, then `addSolid(mut w, s)` or `setSolid(mut w, slot, s)` | move it |
| `liquid.impulse(w, slot)`, `angularImpulse(w, slot)` | what the water did to it |
| `liquid.pressure(w, p)`, `level(w, p)`, `flowAt(w, p)`, `position(w, i)`, `velocity(w, i)` | the state |
| `liquidshape.takes(s)`, `solid(s, id)`, `addTo(mut w, s, id)` | a `rigidshape` collider as a solid |

### Fine liquid: `liquid.calm`

With 64 or more cells on a side, a splash can gain energy out of nothing after about 0.7 s. `o[liquid.calm] = 1` prevents that. Bloodshot has no such setting, so it is off by default, and every result is then the same to the last bit as without it. When a film simulates such a box without the setting, `liquidsolver` prints one line that names it.

**The cause is Bloodshot's method, not the port.** The formulas were compared with upstream one by one. Its programs may not be run here, and its own tests use the band only in tiny boxes for a fraction of a second. Two things go wrong, both only with a band of particles (`liquid.band`):

1. **Below the band** a face of the grid can be reached by a single distant particle. Its speed then comes from the slopes of that particle alone (`liquid.affine`), and the error feeds itself. The level of the water already keeps its carried value there. With the setting the speeds do too, below `max(0.75, band - 1)` cells.
2. **At an open side** water that touches the side counts as deep, so new water flows in from outside. With the setting, air begins half a cell beyond an open side, as the pressure solver already has it.

Both rules are needed. With only the second, the energy of an open box still climbs by 2,125 J.

A dam falls in a box of 64 x 64 x 64 cells of 1 cm, at 60 frames a second. "Climb" is the most that the energy rises above its lowest value so far:

| | Off | On |
| --- | --- | --- |
| Open top, water with tension and sheets, CPU, 60 frames: top speed | 70 m/s | 8.3 m/s |
| The same run: most water, from 63 l | 114 l | 66 l |
| The same run: time | 15 min | 3 min |
| Closed lid, GPU, 72 frames, five starts: climb | 33 to 1,334 J | 15 to 49 J |
| Closed lid, two of these starts with particles everywhere (`band` 0): climb | 15 and 22 J | |
| Open top, GPU, 180 frames: climb | | 9 to 11 J |
| 32 x 32 x 32 cells of 2 cm, 240 frames: climb | 5.8 J | 4.8 J |
| The same run: water, from 70 l | 68.6 to 73.5 l | 69.1 to 73.5 l |

**Still open: under a closed lid the water grows**, also with the setting. That comes with Bloodshot's method too and was left as it is. After 72 frames (1.2 s):

| Closed lid | From | To | |
| --- | --- | --- | --- |
| Setting off | 62.6 l | 100.4 l | +60% |
| Setting on | 62.6 l | 80.9 l | +29% |
| `affine` 0, setting off | 62.6 l | 70.8 l | +13% |
| `band` 0 | 62.6 l | 56.8 l | -9% |

Part of the growth comes from the way the band is refilled: a cell deeper than 0.75 cells with fewer than 4 particles gets up to 8. In trials with the setting's first rule, refilling only empty cells ended at 74.0 l, only empty cells deeper than 1.25 cells at 72.0 l, and only those deeper than 2 cells at 70.5 l.

The dam needs 559,000 particles at the start, and `liquid.mostParticles` stops it at 500,000. That is why it starts with 62.6 l and not with 69.9 l. With a higher limit it grows by 19% with the setting on and by 29% with it off, by 9% without affine motion and by 5% without a band.

`tests/liquidcalm` checks both rules, the line and a dam of 24 x 64 x 24 cells on the CPU. `tests/gpuliquidcalm` checks the box of 64 cells on the GPU. Both fail when the setting is off.

### Rivers

Maps are in map units with z up. Everything about a river is in one `u64[]`, the chart. A shot holds the lens, the time and the weather of one picture.

```
river.sweep(mut edges, reach, river.Section.Bed, 0.0)      // reach from motionflow.through
o = riverflood.options()
a = riverview.carve(edges, blocks, river.domain(x, y, size, reach, warp), o, margin, resolution, workers)
s = riverlight.shot(a, sky)
riverview.aim(mut s, x, y, wide, azimuth, elevation)
riverview.clock(a, mut s, pulse, second, pace)
c = riverview.render(a, s, width, height, workers)          // a canvas
```

| Function | Returns |
| --- | --- |
| `river.sweep(mut edges, reach, section, amount)`, `inlay(mut edges, reach, from)`, `lodge(mut blocks, x, y, size, rise, aspect, yaw)` | beds, shoals, swales, ridges, cracks and blocks |
| `river.problem(edges, blocks, domain)`, `chart(...)`, `channels(a, x, y, wx, wy, bx, by, mut c)` | the network alone |
| `river.height(a, plane, u, v, lod)`, `sample`, `normal`, `chartUv`, `chartPoint` | the baked planes |
| `riverrapids.patch(mut o, x, y, columns, rows, spacing, wavelength, rate)` | asks `carve` for fine waves |
| `riverflood.observe(a, u, v, slot)`, `water`, `foam`, `riverrapids.swell` | the recording at any time |
| `riverlight.vent(mut sky, mark, size, strength, high)`, `gap(mut sky, mark, at, wide, long, drift, strength)` | the weather |
| `riverview.travel(mut o, truck, lift, dolly, pan, tilt, roll)`, `zoom(mut o, ratio)`, `focusOn(mut o, mark, height)`, `finder(o)` | move the lens, or see it as a camera |
| `riverview.index(mut o, ior)`, `follow(mut o, next)`, `slotOf(a, o)` | refraction, the next picture, the time in samples |
| `riverview.gauge(a, slot, w, h)`, `surface`, `heights`, `arrival(a, depth, w, h)` | plans of numbers as a Texture |
| `riverstone.trace(a, mut s, x, sx, sy, ceiling)`, `riverair.top`, `riveroptics.liquid`, `mineral`, `stone` | the parts of a ray |

## Speed

One core, on a machine that other agents were using. Upstream has no benchmark for these solvers, so the sizes are its defaults or those of its tests. Figures are the difference between runs of different length.

| Work | Time |
| --- | --- |
| `wave.evaluate`, 4 bands of 64², 128² and 256² | 1, 4 and 18 ms a frame |
| `waveripple.step`, 128², kernel radius 6 | 2.0 ms |
| `waverivulet.step`, map 128x160, 400 to 600 drops | 0.7 ms |
| `fluidwet.step`, 128² | 0.13 ms |
| `fluidplate.advance`, 256² | 3.4 ms |
| `fluidwhite.step`, 8,000 water particles, up to 65,536 grains | 170 ms |
| `liquidsolver.step`, dam break 32³, 31,000 particles | 55 ms a substep, 118 ms a frame of 1/120 s |
| `liquidsolver.step`, dam break 64³, 90,000 particles | 300 ms a substep |
| `riverflood.record`, 192² and 768² | 0.74 and 7.9 ms a step |
| `riverrapids.record`, 128x96 | 3.6 ms a step |

## Differences

- **Everything runs in `f64`.** Upstream stores `f32` nearly everywhere. Results agree within the tolerances of its tests, not bit for bit. In the liquid the difference grows with time, as in any splash.
- **The river has no CPU reference.** Upstream runs its flood, rapids, ground and picture only in Metal. These are the same schemes written in Vela, on one core for the solvers and on several for planes and pictures. Upstream's default flood (768², 9 seconds, 64 steps a sample) would take almost two minutes and 1.3 GB here, going by the figures above. Use 192 to 384 cells for a draft, or `--gpu`: the planes, the flood, the rapids and the picture then run on the Mac's GPU, where such a flood takes about a second. See [gpusolve.md](gpusolve.md).
- **River planes are doubles.** Upstream's half floats step by 1/32 at heights from 32 to 64, and stones rest on those steps. The recording keeps half floats, four to a word. Texture filters use exact weights where Metal rounds them to 8 bits.
- **A river picture is a canvas of linear light.** Upstream writes into a Metal texture.
- **Plans are numbers in a Texture.** Upstream packs them in the bytes of a PNG.
- **The FFT** reads its turns from a table instead of multiplying them up.
- **Views of the sea** are baked by processes that exchange files in `/tmp`.
- **Spray and mist** return Clouds and Meshes instead of upstream's puff records.
- **`waverivulet`** finds the radius of a drop with a power and one Newton step.
- **`fluidsurface`** splats each kernel into the bricks it touches instead of asking every sample for its neighbors.
- **`fluidskin`** tags cells exactly and does not use fused multiply-add.
- **Liquid solids** hold a rotation matrix instead of a quaternion, and a free shape is a Grid (`liquid.field`). As upstream, a capsule and a field collider have no liquid solid.
- **`liquid.calm`** is not in Bloodshot. It is off by default and described above.
- **The volume of the splash picture reads 77.6 ml at first and 82.6 ml after 8 frames**, measured from the level set. Sheets thinner than a cell count as thicker.
- **Tests that count allocations** are left out, because Vela cannot count them.

## Requests

None. `riverview.finder` calls `camera.roll`, which is in the working tree but not committed yet.

## Language gaps

- **A Result cannot carry a buffer.** `riverview.carve`, `wave.oceanOf` and other makers stop the program where upstream returns an error. Callers can ask the package's `problem` first.

  ```
  fn chart(n: u64) -> Result<u64[]> {
  // [result_type] a Result can carry text, a Blob, a number, a bool, an enum or a struct
  ```

The other gaps met here are items 1, 2, 4, 7, 9 and 10 of LANGUAGE_GAPS.md. Item 9 decided the shape of the inner loops of `liquidgrid`, `liquidpressure` and `riverflood`.
