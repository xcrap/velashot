# matter

Particles, dust, smoke, fire, frost, lightning, trees, the light inside dense smoke, and a solver for sand, snow, mud and jelly. Run `./velashot test` with these names, and with `VELASHOT_TEST_JOBS=2` on a busy machine, since it starts six at once. The slowest took 16 to 19 seconds each:

```
particle particlebillow particleemit particlevolume particledebris
organic organicgrowth organicbark organicleaf organicwind organicfuzz
pyro pyrobed pyrofire pyroflame pyrofield pyrotile pyroair pyroflare pyroarc pyrodust pyrofrost
mpm mpmmatter mpmsvd mpmshape sand sandsheet sandripple
tracesmokeball tracesmokeplume tracesmokedust tracesmokeseek tracesmokefire tracesmokerim tracesmokemany
tracesmokewet tracesmokesolve tracesmokewall tracesmokecoal tracesmokewhole tracesmokejet
tracesmokeimpact tracesmokebrick tracesmokespray tracesmokeburst
```

`particlework` (runs a job on several processes), `pyronoise` and `pyrogauge` (looks at a Grid of fire, for tests) have no test of their own.

## Coverage

| Upstream file | State | Notes |
| --- | --- | --- |
| sim/particles/system.blood, forces.blood | done | `particle` |
| sim/particles/emitter.blood | done | `particleemit` |
| sim/particles/billow.blood, billow_bake.blood, puff_jet.blood | done | `particlebillow` |
| sim/particles/debris3d.blood, debris3d_step.blood, debris3d_shapes.blood | done | `particledebris` |
| sim/particles/volume.blood, volume_bake.blood | done | `particlevolume`. The two bridges to dust are in `pyrodust` |
| sim/particles/*_tests.blood (5 files) | done | Tests of the same packages, without the tests that count allocations |
| sim/pyro/plume3d.blood | done | Data in `pyro`, exclusion boxes in `pyrofield`, exhaust in `tracesmokejet`, steam boxes, the five renders and the flags `coupled`, `vapor` and `impact` in `tracesmoke` |
| sim/pyro/ember3d.blood, discharge3d.blood | done | `pyro` |
| sim/pyro/cryo3d.blood | done | `pyrofield` |
| sim/pyro/dbm_arc.blood, dbm_arc_solver.blood, dbm_arc_mesh.blood | done | `pyroarc` |
| sim/pyro/dust.blood, dust_solver.blood, dust_solver_bounds.blood, dust_export.blood | done | `pyrodust` |
| sim/pyro/frost_ice.blood, frost_ice_inclusions.blood | done | `pyrofrost` |
| sim/pyro/*_tests.blood (4 files) | done | Tests of the same packages, without the test that counts allocations |
| linux/trace/fire/bed.c | done | `pyrobed` |
| linux/trace/fire/domain.c, clock.c, clock.h, flow.c, pressure.c, domain.h | done | `pyrofire`, the size of the box in `pyrobed` |
| linux/trace/fire/refine.c, trail.c, lighting.c | done | `pyroflame` |
| linux/trace/fire/leaf.c | done | Spread in `pyrobed`, blades in `pyroflame`, charring in `tracefire` |
| linux/trace/fire/rays.c | done elsewhere | `tracefire` |
| mac/shaders/pathtrace_aether_sim, aether_sim_flow and aether_pyro | done | `pyroair`, `pyroflare`, `pyrotile` |
| mac/shaders/pathtrace_aether_light | done | `tracesmokecone`, creases in `pyroflare.steam`, droplets in `pyroflare.droplets` |
| mac/shaders/pathtrace_aether_trace_phase, track, segment and multi | done | `tracesmokebox`, `tracesmokelobe`, `tracesmokewalk`, `tracesmokefine`, `tracesmokemany` |
| mac/shaders/pathtrace_aether_r5, mac/pathtrace_aether_r5_mac.m | done | `tracesmokeorder`, the coupled half in `tracesmokesolve` |
| mac/shaders/pathtrace_exhaust, aether_packets, mac/pathtrace_aether_coupled.h | done | `tracesmokesolve`, lamps in `tracesmokelamp` |
| mac/shaders/pathtrace_aether_trace_coupled | done | `tracesmokewet` |
| mac/pathtrace_aether_mac.m, aether_trace_mac.m, plume_mac.m, plume_distill_mac.m, plume_emit.h | done | `tracesmoke`, without buffers and caches of the GPU |
| mac/pathtrace_sparse_mac.m, shaders sparse_bricks, sparse_mac, sparse_mgpcg | done | `tracesmokebrick`, the gas. The liquid part (`BS_D3_LIQUID`) belongs to the fluids agent |
| mac/pathtrace_impact_mac.m, impact_exec_mac.m, shaders impact, impact_solve | done | `tracesmokespray` and `tracesmokeburst` |
| mac/pathtrace_impact_bridge_mac.m, shaders impact_bridge, sparse_sample | done | `tracesmokeshot`. Only extinction is recorded, the one part that the renderer reads |
| sim/organic/tree_species.blood | done | `organic` |
| sim/organic/growth3d.blood | done | `organicgrowth` |
| sim/organic/tree_pipe.blood | done | `organicbark` |
| sim/organic/tree_foliage.blood | done | `organicleaf` |
| sim/organic/tree_wind.blood | done | `organicwind` |
| sim/organic/groom_fuzz.blood | done | `organicfuzz` |
| sim/organic/groom3d.blood | done elsewhere | `worldgroom`, by the tracer agent |
| sim/organic/botanical_tests.blood | done | Tests of the same packages |
| sim/mpm/world.blood, solver.blood | done | `mpm` |
| sim/mpm/constitutive.blood | done | `mpmmatter` |
| sim/mpm/svd3.blood | done | `mpmsvd` |
| sim/collider.blood, MPM half | done | `mpmshape` |
| sim/mpm/mpm_tests.blood | done | Tests of the same packages |
| sim/sand/slope.blood, slope_init.blood | done | `sand` |
| sim/sand/slope_mesh.blood | done | `sandsheet` |
| sim/sand/ripples.blood | done | `sandripple` |
| sim/sand/*_tests.blood (2 files) | done | Tests of the same packages |
| host/tests/particle_forces_tests.blood | done | `particle` |
| host/tests/pathtrace_pyro_stier_tests.blood | partial | Solver, detail and blackbody in `pyroair` and `pyroflare`, the light of a fire in its smoke in `tracesmokefire`. Its wet floor and drawn embers need a scene and are left out |
| host/tests/pathtrace_pyro_tests.blood, pathtrace_cryo_tests.blood | partial | The numeric parts. The rest compares pictures of the Metal renderer |
| host/tests/pathtrace_plume_tests.blood | done | `tracesmokeplume`, `tracesmokedust`, `tracesmokeseek`, `tracesmokefire`, `tracesmokerim`, `pyrofield`. The box of 320 cells has 192 here |
| host/tests/pathtrace_multi_plume_tests.blood | done | `tracesmokemany` with lumps of a known shape, `tracesmokerim` with the solver |
| host/tests/pathtrace_mist_tests.blood | done | `tracemist`, by the tracer agent |
| host/tests/pathtrace_transport_tests.blood | partial | 10 of 12 in `tracesmokewet`, `tracesmokesolve` and `tracesmokewall`. The metal plate and the standing water need a scene and are left out |
| host/tests/pathtrace_sparse_tests.blood | done | `tracesmokebrick`, `tracesmokespray`, `tracesmokeburst`, on smaller grids. The full sizes are measured below |

## Functions

The top of every package shows how to call it. These are the calls that other packages need.

| Call | Gives |
| --- | --- |
| `particle.system(seed)`, `fill(s, t, mut cloud)` | the living sprites at a time, as a Cloud |
| `particleemit.burst`, `trail`, `events`, then `at(e, f, t)` | a Cloud of particles in space |
| `particleemit.puffs(e, f, t, how, mut puffs)` | puffs for `particlebillow` |
| `particlebillow.bake(puffs, low, high, voxel, spec, workers)`, `fit(...)` | a Grid of density |
| `particlevolume.bake(v, f, t, workers, mut maps, mut parts)`, `show(mut d, parts, xf)` | volumes in a draft of `worldwide` |
| `particledebris.pose(c, cuts, k, t, how)`, `shutter(...)` | a Mesh, or two with the same vertices |
| `organic.species(kind, seed)`, `grow(o)` | the skeleton of a tree |
| `organicbark.tubes(nodes, o, mut binds)`, `organicleaf.blades(leaves, o, curl, mut owners)` | Meshes |
| `organicwind.pose(nodes, w, t)`, `bark(...)`, `foliage(...)` | the same Meshes in the wind |
| `organicfuzz.grow(mut g, m, scale, o)` | guides for `worldgroom` |
| `pyro.plume`, `dust`, `fire`, `jet`, `embers`, `mist`, `discharge` | the data of a source |
| `pyrobed.start(p, low, high)`, `stamp(...)`, `block(...)`, `spread(...)` | what stands in the air of a fire |
| `pyrofire.start(p, jets, bed, anchors)`, `advance(mut f, age)` | the state of a fire |
| `pyroflame.refine(f, age)`, `coals(...)`, `scatter(...)`, `blades(f, m, xf, age)` | flames, embers, lit smoke, burnt leaves |
| `pyroair.start(p, jets, bed, movers)`, `mover(...)`, `drag(...)`, `advance(mut f, age)` | the state of a plume with `pyro.SOLVER` flags |
| `pyrotile.bake()`, `pyroflare.refine(f, tiles, age, workers)` | flames of such a plume, with detail |
| `pyrofield.cold`, `jet`, `shell`, `exhaust`, `bake`, `mount`, `exclude` | cold vapor and plasma without a simulation |
| `pyrofield.box(mut boxes, pose, half, feather)`, `excludeAll(mut g, boxes, first)` | up to 16 boxes cut out of a Grid at once |
| `pyrobed.startEven(p, low, high)` | the same as `start`, with sides of a multiple of 8 cells. Nothing uses it unless you call it |
| `tracesmoke.look(p)`, then `sun`, `sky`, `dome`, `feather`, `point`, `lamp`, `profile`, `exhaust` | the settings and lights of dense smoke |
| `tracesmoke.plume(mut f, tiles, look, workers)` | a block from the state of `pyroair` |
| `tracesmoke.bake(look, open, close, burnt, hearths, coals, blocked, workers)` | a block from any two Grids of smoke |
| `tracesmoke.air(...)`, `steamBox(mut g, center, half, extinction, absorption)` | Grids of steam without a solver |
| `tracesmoke.impact(look, folder, control, low, span, nx, ny, nz, workers)` | a block from a recorded impact |
| `tracefire.append(mut d, block)` | the block in a scene, up to 16 of them |
| `tracesmokemany.look(...)`, `cross(...)` | the light along one ray, with and without the finest detail |
| `tracesmokewalk.truth(w, block, p, d, far, time, mut r)` | the same by a slow random walk, to check the others |
| `tracesmokebrick.start`, `activate`, `step` | gas on a sparse grid |
| `tracesmokespray.fine`, `coarse`, `seam`, `box`, `tube`, `inlet`, then `tracesmokeburst.advance` | an exhaust that hits water on a pad |
| `tracesmokeburst.capture`, `shutter`, `measure` | a recording for `tracesmoke.impact`, and its measures |
| `pyroarc.solve(o, grounds, solids)`, `tubes(...)`, `lights(...)` | an arc, its Mesh, its lights |
| `pyrodust.start(c)`, `events`, `track`, `step`, `bake` | dust of a demolition |
| `pyrofrost.bake(o, seeds)`, `veils`, `bubbles`, `cloud` | frost, cracks and bubbles in ice |
| `mpm.world(mut w, o)`, `addMatter`, `pushBox`, `step(mut w, dt)`, `cloud(w, shutter)` | grains |
| `mpmshape.addTo(mut w, s, id)` | a solid of `rigidshape` in the solver |
| `sand.slope(o, ground)`, `pour`, `slump`, `step`, `sandsheet.surface(s)` | a slope and its Mesh |
| `sandripple.bake(w, h, o)` | a tiling Texture of heights |

**A frame of fire.** Advance to `age`, refine, burn the leaves for the open shutter, advance to `age + shutter`, refine, then `coals` and `scatter`, and give all of it to `tracefire.add(mut d, open, close, inside, coals)`. `pyroflame` reads the state of `pyroair` as well.

**Grids of fire.** They have the 16 words of every Grid. Their cells are not cubes, so words 8 to 10 hold the size along x, y and z, and word 4 holds the one along y. Flames have four channels: light as red, green and blue, then extinction. Coals are a count, the number 8, then rows of 8 from word 8: center, power, squared radius and the running sum of the power.

**Burnt leaves.** Every vertex of `pyroflame.blades` carries its burnt share in V of its UV.

**Dense smoke.** Set `pyro.RENDER` and run `pyroair` as before. Then

```vela
s = tracesmoke.look(p)
tracesmoke.sun(mut s, toSun, irradiance)
w = tracesmoke.plume(mut f, tiles, s, 4)
tracefire.append(mut d, w)
```

To light a plume from the actual scene, finish the lamps and solid geometry before the bake. Building a world keeps the draft intact, so the resulting plume can be appended to the same draft.

```vela
solids = worldwide.build(mut d)
s = tracesmoke.look(p)
block = tracesmoke.plumeScene(mut f, tiles, s, 4, solids)
tracefire.append(mut d, block)
```

For existing grids use `tracesmoke.bakeScene(look, open, close, burnt, hearths, coals, blocked, workers, solids)`. Both entry points add scene lamps to any lights already in the settings. Use `tracesmoke.scene(look, solids)` separately only when you want the light settings without baking solid shadows.

The scene supplies the scattering multiplier, spot cone and barn doors, panel orientation and cosine, and the mean intensity of silk and diffuser panels. A bake supports up to four projected slides and photometric maps in total. Each uses 32 × 32 samples. For uncoupled smoke, solid visibility is sampled at the center of each lighting cell at mid-shutter for the sun, up to eight grid lights and two point lights used by random walks. A panel casts its shadow from its center. This approximates a hard shadow and cannot resolve blockers smaller than the grid. Coupled steam keeps its existing solid-cell field.

`vapor` and `coupled` need NullScatter, Hybrid or NeumannP1. Use NullScatter where light must be right, since the others are approximations (see below).

**Impacts.** Upstream reads recordings that a script outside `src` makes, and neither program comes with any. `tracesmoke.impact` stops with "Missing or invalid D3 shutter" and the name of the file when one is missing. `tracesmokeburst` makes recordings in the same format:

```vela
open = tracesmokeburst.capture(a, b)
issue = tracesmokeburst.advance(mut a, mut b, mut c, i)
close = tracesmokeburst.capture(a, b)
host.write(folder + "/f18.d3", tracesmokeburst.shutter(a, b, open, close, 18, false, i))
```

**Mist.** `pyro.mist` gives 12 words that `tracemist` evaluates. It is not baked.

## Layout of dense smoke, for the GPU

The scene holds a chain of blocks. World word 29 is the first word of the first one. All offsets below count from the first word of a block, all numbers are 64-bit words, and doubles are stored by their bits.

| Head word | Meaning |
| --- | --- |
| 0, 1 | Grids of the flames at the opening and the close of the shutter: red, green, blue, extinction |
| 2 | the light grid, a Grid of half the size: red, green, blue, burnt share |
| 3 | coals: a count, the number 8, then rows of 8 from word 8 |
| 4 | the kind: 0 a fire of `pyroflame`, 1 MipCone, 2 MipSH, 3 NullScatter, 4 Hybrid, 5 NeumannP1 |
| 5 | the distance to the next block, 0 for the last |
| 6 | the settings, 176 words (`tracesmokebox`, from `FLAGS` to `ROWS`) |
| 7 | the coupled part, or 0 |

- **Settings.** `tracesmokebox.vel` names every word. Words 4 to 7 of the settings are offsets as well: the bricks, the second light grid with the direction of light, the first collisions and the phase table of NeumannP1. Word 71 is the finest detail.
- **Bricks.** A Grid with two channels: the most and the least extinction of 8 x 8 x 8 cells and the two cells around them. Free flights skip empty bricks with it.
- **Coupled part.** 24 words, described at the top of `tracesmokewet.vel`, then columns, lamps, profiles of 32 x 32 gains, and the light after one to four flights. The Grids of the block hold the extinction of droplets in channel 0 and that of everything in channel 3. Channels 1 and 2 are empty.
- **Plain steam.** With `steamOnly` and without `coupled`, channel 0 holds the brightness of creases, from 0.62 to 1, and not light.
- **Finest detail.** 16 words, described at the top of `tracesmokefine.vel`, then four maps of the flow, the light again but smoother, and the tile of noise. Only a lone plume of steam or dust with MipSH has it, and only rays from the camera with a pixel width see it.
- **Recordings.** `tracesmokeshot.vel` describes the bytes of a D3 file.
- **Sparse gas.** `tracesmokebrick.vel` describes the pool. A brick has 512 cells, the 256 even ones first. Each field is one run of `CAP * 512` doubles.

## Speed

One core, on a machine that other agents were using. Upstream has benchmarks for the first two rows only. Other sizes are its defaults or those of its tests.

| Work | Time |
| --- | --- |
| `particle.fill`, 100,000 particles | 14 ms a frame |
| `particle.fill`, 1,000,000 particles | 140 ms a frame |
| `particledebris`, 25,000 flakes, 450,000 vertices | 112 ms to build, 68 ms for both ends of the shutter |
| `particlebillow.bake`, 1.69 million cells | 0.44 s |
| `pyrofire.advance`, 101,000 cells | 84 ms a tick of 1/60 s |
| `pyroair.advance`, `pyro.fire` or `pyro.dust`, 147,000 cells | 310 ms a tick, at a load of 20 |
| `pyroflare.refine`, the same plume | 1.8 s, or 0.6 s with 4 processes |
| `tracesmokebrick.step`, lock exchange of 128 x 32 x 32, 24 iterations | 160 ms |
| `tracesmokeburst.advance` for 1/60 s, 14 steps, 2200 fine and 275 coarse bricks | 16 to 64 s at a load of 25 to 55, 21 s of processor time |
| `pyrodust.step`, 32³ and 64³ | 70 and 483 ms |
| `pyroarc.solve`, lightning and tesla | 2 and 16 ms |
| `pyrofrost.bake`, 512² | 0.31 s |
| An oak: grow, mesh, then each frame in the wind | 2, 6 and 8 ms, 45,000 vertices |
| `mpm`, 64³ cells, 156,000 particles | 112 to 125 ms a substep, 12 to 16 substeps for 1/240 s |
| `sand.step`, 101² and 256² | 1.5 and 6 ms, the mesh 12 and 91 ms |
| `sandripple.bake`, 512² | 106 ms |

The hooks for `pyroair` made `pyrofire` about 6 % slower. Its results did not change by a bit.

## Measured against upstream's tests

| Test | Result |
| --- | --- |
| Sand cone at an angle of repose of 31° | 30.5°, and 30.9° at three other scales |
| Avalanche from a steep slope | rests at 31.8° |
| Sand column in `mpm`, friction 15° and 38° | flanks of 12.5° and 33.6° |
| Volume of a sand slope | kept to one part in 10⁹ |
| Wind ripples, 14 asked for | 15 waves, windy side 1.43 times as long |
| Reflection in `pyroair` keeps at least 1.25 times the motion | 1.71 with upstream's 48 cells |
| A slab stops at least 90 % of the smoke above it | nothing passes |
| A moving box brings at least 1.1 times the smoke to its side | 17 times with upstream's 40 cells |
| Ten times the power of a fire gives 8.5 to 11.5 times the light | holds |

| Gas on a sparse grid, lock exchange of 128 x 32 x 32: fronts of 0.45 to 0.55, residual below 0.01 | 0.5045 and 0.5027, residual 7e-6, mass lost 3e-14 |
| Spin from a slanted density, at least 100 times that of even gas | 0.024, and exactly 0 in even gas |
| Impact, 24 frames in upstream's region of 240 x 120 x 192 m: CFL up to 0.641, residual below 0.01, balances below 1e-4 | 0.606, 0.0015, 3e-12 |
| Water that enters in 24 frames, 896.39 to 896.41 kg | 896.40 |
| Moist parcel, 302.401 to 302.405 K | 302.4034 |

## The light of dense smoke against the truth

`tests/tracesmokeball.vel` puts a lump of 32³ cells with a depth of up to 8 under a light, and compares the mean red with a plain random walk that shares no code with the packages. The albedo is 0.95. The slow walk of the package, `truth`, agrees with it within 0.4 %.

| Render | Sun | Sun, scattering forwards (0.6) | Even sky | Bake | One ray |
| --- | --- | --- | --- | --- | --- |
| MipCone | −70 % | −66 % | −47 % | 7 ms | 8 µs |
| MipSH | −26 % | −36 % | −25 % | 8 ms | 24 µs |
| NullScatter | −4 % | −2 % | −1 % | 1 ms | 4 µs, with noise |
| Hybrid | −45 % | −58 % | −17 % | 15 ms | 1.5 µs, with noise |
| NeumannP1 | +9 % | −23 % | −38 % | 19 ms | 35 µs |

The errors are those of upstream's approximations as ported. I could not run upstream to compare. NullScatter takes two shortcuts that the truth does not: it blunts late collisions and caps their light.

Steam with `vapor`, against walks:

| Scene | NullScatter | Hybrid | NeumannP1 |
| --- | --- | --- | --- |
| Recorded impact in the sun, walk 0.0913 | 0.0913 to 0.0916 | 0.0977 | 0.0970 |
| The same under an even sky, right is 0.436 | 0.435 | 0.302 | 0.302 |
| A sheet of soot that should take exp(6) | +0.2 % | +0.1 % | +0.1 % |
| An even sky through depths of 3, 6 and 12, right is 1 | 1.002, 0.986, 0.971 | 0.995, 0.990, 0.981 | the same |

- **Hybrid and NeumannP1 depend on the cells.** They gather light on a grid of half the size, and lose it where one such cell is as deep as light gets. A box with an extinction of 31 gave −15 % and −23 % with 48 cells, and −7 % and −10 % with 96. At an extinction of 125 they lose most of the light. Keep a cell of the light grid thinner than about 0.3 in depth, or use NullScatter.
- **MipSH in an impact** is 3.5 times too bright in the sun and black under an even sky. Upstream calls that kernel a diagnostic. Choose another render.
- **Rays through coupled steam** take 6 to 14 µs, and up to 300 µs in a dense curtain. The bake takes 140 to 670 ms for 64³ to 96³ cells.
- **A plume of `pyro.dust` with 64 cells** takes 13.7 s to simulate and 0.5 to 0.8 s to bake, and a ray takes 0.3 µs (NullScatter, Hybrid) to 25 µs (NeumannP1).

## Differences

**Dense smoke (`tracesmoke*`)**

- Upstream has this in Metal only. There is no CPU reference, so it is the same scheme in Vela, checked with upstream's thresholds and with random walks.
- Doubles make three things of upstream unneeded: the clamps of half floats, the scale of very bright fires, and light that packets add in whole numbers.
- Packets of light from a column number 131,072 and not 2²⁶. `tracesmoke.camera` changes that.
- Coupled smoke stands alone in its scene, takes light only from the lamps that `tracesmoke` got, and is shaded only by the cells in `blocked`. As upstream, its sky covers the whole sphere. For other smoke the ground below shines with the light that sun and sky give it.
- A picture of the sky counts with its mean light. Profiles of lamps become tables of 32 x 32.
- A plain fire in a chain has no feather. Upstream stops after 96 steps in a brick, which is left out.
- Boxes that stay free of smoke are cut out of the Grids. With several boxes use `pyrofield.box` and `excludeAll`: the smallest share counts, as upstream. One `exclude` after the other multiplies the shares where feathers meet.
- `tracesmokeburst.advance` runs a whole interval in one call. Upstream splits it over command buffers.
- The recordings folder is an argument and not the variable `BLOODSHOT_IMPACT_DIR`.
- Upstream's probe runs 24 frames four times: at rest, without water, and twice with both. The test here has air at rest, water at the bells, and two short runs that must match bit for bit. The 24 frames with exhaust and water ran once, by hand.

**Numbers**

- Everything is computed in doubles. Upstream uses `f32`, and half floats on the GPU. Chaotic results, such as single grains in `mpm`, a puff of a fire late in its life or a branch of an arc, therefore end elsewhere. The measures above hold.
- `particle.floorLine` accepts a normal of any length. Angles of rolling puffs are reduced to one turn.
- Fires run on one core. Upstream uses up to 16 threads.

**Plumes with solver flags (`pyroair`, `pyroflare`)**

- Upstream has this solver in Metal shaders only, and its CPU path refuses such plumes. There is no CPU reference, so this is the same scheme written in Vela, checked with upstream's thresholds and not against its pixels.
- **Use sides that are multiples of 8 cells with `multigrid`.** Upstream rounds sides to multiples of 4. With 28 or 36 cells a coarser grid gets an odd side, the pressure is about 1.5 % uneven, and the test plume drifted 3.5 and 8.7 cells to one side. With 24, 32 and 40 cells, or without `multigrid`, it stayed within 0.6. Upstream's formulas do the same, so I kept them.
- **`pyro.dust` shows flat stripes where its cap spreads**, strongest around tick 72 of the 144-tick cycle. Upstream's slow maps stretch the noise sideways there. With the maps set to zero the stripes are gone. The wide scattering of upstream's renderer probably hides some of it.
- Air at the top row of an open box reaches about 7 m/s for `pyro.dust` and stays there. Upstream only stops it for `advectReflect` and `combustion`. Leave room above the smoke.
- **Keep walls away from the open sides of a `multigrid` plume, or make them thick.** The coarser grids lose a wall of one or two cells unless it lines up with theirs, and then steam is drawn to it. With 48 cells, a wall 1.2 from the middle took 64 % of the steam out of the air, and the same wall at 1.0 took 10 %. Without `multigrid` the loss is 0. Upstream's formulas do the same.
- The box may have up to 485 cells a side, as upstream, or 176 for SingleScatter. The state of 320 x 107 x 107 cells takes about 3.6 GB.
- A plume with `flowMap` has no checkpoints, so a jump back runs from the beginning. The state takes 968 bytes a cell.
- `steamOnly` gives no light. Its creases are darkened by `tracesmoke`.
- Tests use smaller grids than upstream to stay under 20 seconds. They also passed at upstream's sizes.

**Other**

- Cold vapor, exhaust and the steam box are evaluated by shaders upstream. Here they are baked into Grids, one for each end of the shutter.
- A solid box that stands still is `pyrobed.block`. One that only hides smoke is `pyrofield.exclude`.
- `particlebillow.bake` uses cubic cells, `fit` cells that fit the box.
- `mpm` uses the solids of `liquid`.

## Requests

- **native.** `docs/port/native.md`, lines 109, 118 and 119, still say that the impact and NeumannP1 are missing. They are in `tracesmoke`.
- **Your decision.** `pyrobed.startEven` rounds the sides of a plume up to multiples of 8 and removes the drift of `multigrid`. It is off: `start` rounds to 4 as upstream. To make it the rule, call it in place of `start`.

## Language gaps

Checked with Vela 0.8.0-dev. Constants, enums, `break`, `floats` and the location of runtime errors have arrived since LANGUAGE_GAPS.md was written.

**A name first set in both arms of an `if` does not exist after it.** Every such value needs a dummy first, and a wrong dummy goes unnoticed.

```vela
if a > 2 { b = 1.0 } else { b = 2.0 }
print(text(b))                           // [unknown_name] undefined name 'b'
```

**A function cannot read one part of a buffer and write another.** Solvers keep all fields in one buffer, so helpers take the whole state as `mut` and offsets, and nothing stops them from writing to the wrong field.

```vela
one(a, 0, mut a, 2)                      // [borrow_conflict] 'a' needs exclusive access for this call
```

**Buffers of words and of doubles do not mix.** A helper written for `u64[]` has to be written again for `f64[]`.

```vela
b = array(2)
fill(mut b)                              // [type_mismatch] expected f64[], found u64[]
```
