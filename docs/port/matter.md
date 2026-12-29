# matter

Particles, dust, smoke, fire, frost, lightning, trees, and a solver for sand, snow, mud and jelly. Run `./velashot test` with these names, one or two at a time. Together they take about two minutes; the slowest, `pyrofire`, `pyroflame`, `pyroair` and `pyroflare`, took 16 to 19 seconds each on a busy machine:

```
particle particlebillow particleemit particlevolume particledebris
organic organicgrowth organicbark organicleaf organicwind organicfuzz
pyro pyrobed pyrofire pyroflame pyrofield pyrotile pyroair pyroflare pyroarc pyrodust pyrofrost
mpm mpmmatter mpmsvd mpmshape sand sandsheet sandripple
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
| sim/pyro/plume3d.blood | partial | Data in `pyro`, exhaust, steam box and exclusion box in `pyrofield`. The flags `coupled`, `vapor` and `impact` and the five renders with multiple scattering are light transport and are missing |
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
| mac/shaders/pathtrace_aether_light, packets, r5 and trace_* | left out | Light transport of the dense plume. See Requests |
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
| host/tests/pathtrace_pyro_stier_tests.blood | partial | Solver, detail and blackbody in `pyroair` and `pyroflare`. The test of albedo needs multiple scattering |
| host/tests/pathtrace_pyro_tests.blood, pathtrace_cryo_tests.blood | partial | The numeric parts. The rest compares pictures of the Metal renderer |
| host/tests/pathtrace_plume, multi_plume and mist tests | not started | They test the renderer, not the data |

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

**Mist.** `pyro.mist` gives 12 words that `tracemist` evaluates. It is not baked.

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

## Differences

**Numbers**

- Everything is computed in doubles. Upstream uses `f32`, and half floats on the GPU. Chaotic results, such as single grains in `mpm`, a puff of a fire late in its life or a branch of an arc, therefore end elsewhere. The measures above hold.
- `particle.floorLine` accepts a normal of any length. Angles of rolling puffs are reduced to one turn.
- Fires run on one core. Upstream uses up to 16 threads.

**Plumes with solver flags (`pyroair`, `pyroflare`)**

- Upstream has this solver in Metal shaders only, and its CPU path refuses such plumes. There is no CPU reference, so this is the same scheme written in Vela, checked with upstream's thresholds and not against its pixels.
- **Use sides that are multiples of 8 cells with `multigrid`.** Upstream rounds sides to multiples of 4. With 28 or 36 cells a coarser grid gets an odd side, the pressure is about 1.5 % uneven, and the test plume drifted 3.5 and 8.7 cells to one side. With 24, 32 and 40 cells, or without `multigrid`, it stayed within 0.6. Upstream's formulas do the same, so I kept them.
- **`pyro.dust` shows flat stripes where its cap spreads**, strongest around tick 72 of the 144-tick cycle. Upstream's slow maps stretch the noise sideways there. With the maps set to zero the stripes are gone. The wide scattering of upstream's renderer probably hides some of it.
- Air at the top row of an open box reaches about 7 m/s for `pyro.dust` and stays there. Upstream only stops it for `advectReflect` and `combustion`. Leave room above the smoke.
- The box is limited to 176 cells a side. Upstream allows 485 for these plumes.
- A plume with `flowMap` has no checkpoints, so a jump back runs from the beginning. The state takes 968 bytes a cell.
- `steamOnly` gives no light. Upstream also darkens its creases inside the multiple-scattering integrator, which is left out.
- Tests use smaller grids than upstream to stay under 20 seconds. They also passed at upstream's sizes.

**Other**

- Cold vapor, exhaust and the steam box are evaluated by shaders upstream. Here they are baked into Grids, one for each end of the shutter.
- A solid box that stands still is `pyrobed.block`. One that only hides smoke is `pyrofield.exclude`.
- `particlebillow.bake` uses cubic cells, `fit` cells that fit the box.
- `mpm` uses the solids of `liquid`.

## Requests

- **tracer.** Multiple scattering for dense smoke (`MipCone`, `MipSH`, `NullScatter`, `Hybrid`, `NeumannP1`), `coupled`, `vapor` and `impact`, and more than one fire in a scene. Until then these plumes are lit by `pyroflame.scatter`, which scatters once.
- **fluids.** `docs/port/fluids.md` line 57 says that the MPM half of `sim/collider.blood` still waits. It is done in `mpmshape`.
- **bodies.** The same in `docs/port/bodies.md`, lines 31, 54 and 210.
- **Your decision.** Rounding the sides of a `multigrid` plume up to multiples of 8 would remove the drift but no longer match upstream. It is one line in `pyrobed`.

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
