# Simulations on the GPU

With `--gpu` a film solves its simulations on the Mac's GPU. The CPU solvers stay the default, and without `--gpu` their results are the same to the last bit as before. So far the liquid of `packages/liquidsolver`, the surface of `packages/fluidsurface`, the impact of `packages/tracesmokeburst`, the air of fire, smoke and dust in `packages/pyrofire` and `packages/pyroair`, their detail and light in `packages/pyroflame` and `packages/pyroflare`, the light in dense smoke and coupled steam of `packages/tracesmoke`, the sprites of `packages/particle`, the rivers of `packages/riverview` and [granular materials](gpumpm.md) run there.

A film needs no change. `liquidsolver.step`, `fluidsurface.build`, `tracesmokeburst.advance`, `pyrofire.advance`, `pyroair.advance`, `pyroflame.refine` and `scatter`, `pyroflare.refine`, `steam` and `droplets`, `tracesmoke.bake`, `particle.fill`, the painter of the stage, `riverview.carve` and `riverview.render` look for `--gpu` themselves.

## Coverage

| Part | State |
| --- | --- |
| Liquid with narrow band, sheets, surface tension (explicit and implicit), contact angles, adhesion, all viscosity models, solids and cups, impulses on solids | GPU |
| Surface of a liquid (`fluidsurface.build`), ellipsoids and balls | GPU |
| Impact (`tracesmokeburst.advance`): exhaust, spray, steam and dust on both grids, solids, wind, vortices | GPU. The CPU finds the bricks that each interval needs and chooses the length of the steps |
| Air of fire, smoke and dust plumes (`pyroair.advance`): flow maps, multigrid, reflection, settling dust, solids that move | GPU |
| Air of a plain fire (`pyrofire.advance`): streams, blasts, fuel, ash, checkpoints | GPU |
| Detail and light of fire and smoke (`pyroflame.refine` and `scatter`; `pyroflare.refine`, `steam` and `droplets`) | GPU |
| Light grids of dense smoke (`tracesmokecone`, `tracesmokeorder`): cones, orders, sky | GPU. The last step of the orders, a small multigrid, stays on the CPU, where Bloodshot has it on the GPU. It takes 6 ms of the 0.2 s below |
| Light in coupled steam (`tracesmokesolve`): flights, packets of columns, light from all sides | GPU. The CPU sorts the steam into cells |
| Sprites: where each one is (`particle.fill`) and painting them (`stagepaint.dots`) | GPU from 8,192 and 4,096 sprites on. Fewer stay on the CPU, which is about as fast. A source more than 16,384 points away stays there too, because a float cannot place its sprites |
| Rivers: the flood (`riverflood`), rapids (`riverrapids`), loose stones (`riverstone`), light on the ground (`riverlight`) and the picture (`riverview`) | GPU. The smaller levels of the four planes, which take averages, are made on the CPU |
| [Sand, snow, mud and jelly](gpumpm.md) | GPU for `mpm.step` and for `sand.step` on slopes of at least 10,000 columns |
| Dust of a demolition (`pyrodust`) | CPU, as in Bloodshot |

Bloodshot runs both of these on the CPU. Velashot also provides a Metal solver for granular materials. Sand, snow, mud and jelly are in its `sim/mpm`: `world.blood`, `solver.blood`, `constitutive.blood` and `svd3.blood`. The dust of a demolition is in `sim/pyro`: `dust.blood`, `dust_solver.blood`, `dust_solver_bounds.blood` and `dust_export.blood`. No Metal shader and no Objective-C file of Bloodshot has a solver for them. A dust plume, `pyro.dust`, is something else: it runs in the fire solver, which Bloodshot has on the GPU.

If a Mac has no usable GPU, a package can no longer be translated, the memory runs out or the pressure solver breaks down, the CPU takes over with the world as it was before the step. A line names the reason, and all solvers then stay on the CPU for the rest of the run. The same happens in a forked process, because Metal does not survive a fork. The pass of `--render` that only checks the frames uses the CPU without a line.

## Speed

A dam of 0.26 x 0.42 x 0.64 m falls in a box of 64 x 64 x 64 cells, at 60 frames a second. The CPU column is the processor time of one core. The CPU solver has no version for several cores.

| Scene | Frames | CPU | GPU |
| --- | --- | --- | --- |
| Water, 100,000 particles, 1 to 8 substeps a frame | 8 | 15.7 s | 1.2 s |
| Honey, 100,000 particles, 1 to 3 substeps a frame | 4 | 4.8 s | 0.5 s |

A whole second of the water, 600 substeps with up to 500,000 particles, takes 15 s on the GPU and 897 s on the CPU. A substep takes about 25 ms, half of it for pressure. Other work ran on the machine during these measurements.

The surface of the water above after 8 frames, 95,000 particles with a voxel of 5 mm, gives 97,032 triangles:

| Surface | CPU, one core | CPU, 16 processes | GPU |
| --- | --- | --- | --- |
| Ellipsoids | 5.5 s | 2.5 s | 0.07 s |
| Balls, for drafts | 3.0 s | 1.5 s | 0.04 s |

**An impact** with all bells and 1,800 kg of water a second, on a fine grid of 33 m with a pitch of 0.35 m, takes 19 steps a frame:

| Impact | CPU, one core | GPU |
| --- | --- | --- |
| A frame, mean of the first second of film | 8.2 s | 0.21 s |
| Of that, finding the bricks (on the CPU) | 0.07 s | 0.07 s |

The CPU solver has no version for several cores. At the end of that second 1,112 fine and 179 coarse bricks are in use.

**Fire and smoke** in a box of 64 x 96 x 64 cells, a tick of 1/60 s, mean of the first second:

| Air of | CPU, one core | GPU |
| --- | --- | --- |
| A plain fire (`pyro.plume`) | 319 ms | 6.4 ms |
| A fuel fire (`pyro.fire`) | 548 ms | 17 ms |
| A dust plume (`pyro.dust`) | 521 ms | 17 ms |

The CPU solver has no version for several cores.

**The detail and light** for one moment of the same box, on a fine grid of 128 x 192 x 128 cells. A picture with motion blur needs two moments:

| Detail and light of | CPU, one core | CPU, 10 processes | GPU |
| --- | --- | --- | --- |
| A plain fire (`pyroflame.refine`) | 0.28 s | no version | 0.014 s |
| Light in its smoke (`pyroflame.scatter`) | 0.025 s | no version | 0.003 s |
| A fuel fire | 2.3 s | 0.31 s | 0.050 s |
| A dust plume | 1.3 s | 0.27 s | 0.037 s |
| Droplets of coupled steam | 0.31 s | 0.09 s | 0.025 s |

The GPU column was measured while other work kept the machine busy. The CPU columns come from a quiet machine.

**The light in dense smoke and steam** for one picture with motion blur, on the same fine grid of 128 x 192 x 128 cells, on a quiet machine:

| Light in | CPU, one core | CPU, 10 processes | GPU |
| --- | --- | --- | --- |
| Dense smoke, `MipSH` | 0.64 s | 0.25 s | 0.17 s |
| Dense smoke, `NeumannP1` | 0.62 s | 0.28 s | 0.19 s |
| Coupled steam, `Hybrid` | 6.2 s | 1.5 s | 0.26 s |
| Coupled steam with two glowing columns | 14.4 s | 2.7 s | 0.33 s |
| An impact with a cluster of engines | 8.7 s | 2.1 s | 0.40 s |

Most of the GPU's time in dense smoke goes into copying grids. The first bake of a run can take 0.4 s longer.

**Sprites** on a canvas of 1920 x 1080 pixels. The CPU has no version for several cores:

| Sprites | Size in points | Find their places, CPU | GPU | Paint, CPU | GPU |
| --- | --- | --- | --- | --- | --- |
| 16,000 | 4 | 3.3 ms | 1.0 ms | 5.5 ms | 1.5 ms |
| 128,000 | 4 | 26 ms | 6.9 ms | 41 ms | 5.0 ms |
| 512,000 | 24 | 108 ms | 21 ms | 2,235 ms | 16 ms |
| 512,000 with wind and a floor | 4 | 168 ms | 22 ms | 163 ms | 8 ms |
| 1,024,000 | 4 | 230 ms | 51 ms | 326 ms | 34 ms |

The first use in a run takes about 0.2 s longer.

A film with 425,000 sprites of 9 points in each picture of 1920 x 1080 pixels, with everything that a render does:

| | CPU | GPU |
| --- | --- | --- |
| One picture, `--still` | 0.40 s | 0.24 s |
| A picture of a movie, one process | 0.26 s | 0.05 s |
| 120 pictures of a movie, all processes | 3.9 s | 2.6 s |

The check before a render, 2.8 s here, always runs on the CPU.

**A river** on a map of 320 m, with planes of 2048 x 2048 points, a flood of 768 x 768 cells (Bloodshot's default size) and rapids of 192 x 128 cells, on a quiet machine:

| River | CPU, one core | CPU, 10 processes | GPU |
| --- | --- | --- | --- |
| The ground | 10.4 s | 1.3 s | 0.23 s |
| Loose stones | 1.7 s | 0.37 s | 0.12 s |
| Light on the ground | 12.6 s | 1.7 s | 0.14 s |
| Bounced light | 1.8 s | 0.22 s | 0.02 s |
| A second of flood, 552 steps | 3.0 s | no version | 0.07 s |
| Nine seconds of flood, 4,968 steps | 27 s | no version | 0.40 s |
| A second of rapids, 60 steps | 1.7 s | no version | 0.02 s |
| A picture of 960 x 540 with 4 rays | 13.8 s | 1.5 s | 0.04 s |
| A picture of 1920 x 1080 with 4 rays | 54.3 s | 6.0 s | 0.13 s |

The 27 s are nine times the 3.0 s. Each picture brings the whole chart to the GPU again, which takes 11 ms longer for nine seconds of flood than for one. The nine seconds need 4.6 GB of memory at most, for the chart in both places. A film of 24 pictures of 640 x 360 with a small river took 2.0 s with `--gpu` and 75 s without.

The first run after a change of the kernels takes about a second longer, for Metal's compiler.

## How close the two are

One step from the same state gives the same particles, splits, merges and seeds. Speeds differ by about 0.000001 m/s and the volume by 0.00001%. Larger differences appear only where rounding tosses a coin: a cell that is equally far from two walls bends the surface to one of them, and a solid can pass exactly through a corner of the grid. In a box with cells of 1/128 m, which have no rounding, speeds agree within 0.00004% of their size for every feature. `tests/gpuliquid.vel` checks that, and it notices a force that is 0.1% too strong.

A splash is chaotic, so single drops part over time while the whole stays together. After one second of film in a box of 32 x 32 x 32 cells:

| | Water, CPU | Water, GPU | Honey, CPU | Honey, GPU |
| --- | --- | --- | --- | --- |
| Substeps | 239 in 90 frames | 239 in 90 frames | 109 | 109 |
| Volume | 70.100 l | 70.096 l | 72.366 l | 72.429 l |
| Energy of motion | 40.99 J | 40.85 J | 1.641 J | 1.646 J |
| Energy of height | 60.59 J | 60.57 J | 63.55 J | 63.65 J |
| Mean height | 88.10 mm | 88.09 mm | 89.52 mm | 89.59 mm |
| Top of the water | 0.27 m | 0.27 m | 0.29 m | 0.29 m |

The invariants of the CPU tests hold on the GPU with the limits of the CPU tests:

| Check | Limit | CPU | GPU |
| --- | --- | --- | --- |
| Divergence of still water, 120 steps | 0.0001 1/s | 0.0000092 | 0.000065 |
| Volume of still water, 120 steps | 1% | 0.0000026% | 0 |
| Pressure at the bottom against theory | 3% | 0.03% | 0.03% |
| Spin that a turning column keeps | 90 to 105% | 100.33% | 100.33% |
| Two runs | equal bits | equal | equal |

**The surface** has the same triangles in the same order as on the CPU, with corners within 0.3% of a voxel, 0.001% on average. Normals differ by 0.01% at most and the volume by 0.00001%. Vertices have other numbers, because the CPU counts them as it meets them. The programs of `tests/fluidsurface`, `fluidskin`, `fluidspill`, `fluidweb`, `casessurface`, `deformlanding` and `mpm` pass with `--gpu`.

**The impact** has the same bricks and the same steps as on the CPU. After one second of film, for the fine grid:

| | CPU | GPU |
| --- | --- | --- |
| Water | 2,661.278 kg | 2,661.282 kg |
| Water from the inlet | 2,241.000 kg | 2,241.000 kg |
| Heat | 625,119 kJ | 625,116 kJ |
| Momentum | 213,565.4 kg m/s | 213,565.3 kg m/s |
| Outward along the ground | 19,926.06 kg m/s | 19,926.02 kg m/s |
| Highest steam | 13.125 m | 13.125 m |
| Hottest gas below the bells | 1,149.754 K | 1,149.753 K |
| Water that the balance cannot explain | 0.000000003 kg | 0.005 kg |

Single cells differ by up to 0.014 m/s where the gas moves at 129 m/s. Still air stays exactly still. In the scene of the CPU's test, 0.00000013 kg of water are lost after 5 ms, where upstream allows its GPU 0.00001 kg and our CPU test 0.0000001 kg. That is the only limit of `tests/tracesmokeburst` which the GPU does not meet, because it is made for doubles. `tests/gpuburst.vel` has a limit of 0.000001 kg.

**The air of fire and smoke** agrees within single precision after one tick from the same state: every value is within 0.002% of the largest of its field, or within 0.000002. There is one exception. The solver has two rules that jump: gas from outside the box has no wind, and the eight cells around a point bound a correction. If a point lies within a float's rounding of such a border, the two processors can choose different sides. This happened in 2 of the 82 ticks that `tests/gpufire.vel` compares. In one that was traced to the end, a single cell of 13,824 went back to z = 23.50000038 where the box ends at 23.5. The pressure then spreads the jump thinly.

A fire is chaotic, so a second of film differs from run to run as soon as the start differs a little. 24 runs on each processor, with 0.01% of noise in the fifth tick, give the same means for `pyro.fire`:

| After one second | CPU | GPU | Apart |
| --- | --- | --- | --- |
| Smoke | 62,943 ± 450 | 63,043 ± 450 | 0.8 standard errors |
| Heat | 46,589 ± 350 | 46,677 ± 330 | 0.9 |
| Energy of motion | 1,054,400 ± 8,200 | 1,055,000 ± 7,700 | 0.2 |
| Mean height of the smoke, in cells | 66.71 ± 0.17 | 66.71 ± 0.13 | 0.1 |
| Divergence | 0.4653 ± 0.0074 | 0.4635 ± 0.0071 | 0.9 |

**The detail and the light** follow the CPU within single precision: over a whole grid the two are 0.0002 to 0.002% apart. Again a few cells near a rule with a limit can fall on either side of it. Of the steam's creases, 9 of 393,216 differed by more than 0.0005, all in cells without steam. `tests/gpuflare.vel` compares all channels of nine scenes at three ages each, among them jets, torn sheets, both kinds of trails, wood that burns, and steam. Of 39 numbers in the kernels that were changed by 5%, one at a time, it noticed 37. The other two are safeguards that no picture shows.

**The light in dense smoke** is within 0.0001% of the CPU's over a whole grid, and the orders within 0.002%. **In coupled steam** a ray takes the cell that a point falls into, and rounding moves a few points into the next one. Light is up to 0.04% apart over a grid, light from all sides up to 0.12%, and the directions of single flights up to 1%. The sums are within 0.05%. `tests/gpusteam.vel` compares 23 scenes. Of 77 numbers in the kernels that were changed by 5%, one at a time, it noticed 61. The others are limits that no scene reaches, the coarsest level of the cones, and the start of the multigrid.

**Sprites** are the same ones in the same order. Their places are within 0.0005 points of the CPU's, speeds within 0.0004 points a second and the painted colors within 0.00004. `tests/gpusprite.vel` compares 20 systems, among them forces, a floor and one that has run for a day, and six pictures with tails, clips, and light that adds up. It also paints through the stage with and without the switch. Of 66 changed signs and numbers in the kernels it notices 59. The other seven sit in formulas for tiny values or next to a factor of 0. In a film of 1920 x 1080 pixels with 425,000 sprites, 0.6% of the values differ, each by 1 of 255.

**The river** follows the CPU within the 16-bit floats of its recording. A flood does not drift apart as a splash does. In a valley with a surge, stones, a ridge and a crack, with 768 x 768 cells:

| | 1 s, CPU | 1 s, GPU | 9 s, CPU | 9 s, GPU |
| --- | --- | --- | --- | --- |
| Water | 31,441.712 m³ | 31,441.706 m³ | 51,389.884 m³ | 51,390.112 m³ |
| Cells that it has reached | 44,917 | 44,917 | 88,574 | 88,574 |
| Energy of motion | 4,817.49 MJ | 4,817.46 MJ | 7,281.74 MJ | 7,281.66 MJ |
| Water that is foam | 296.004 m³ | 296.006 m³ | 864.101 m³ | 864.097 m³ |
| Squares of the waves of the rapids | 0.00248573 | 0.00248577 | 0.00167717 | 0.00167751 |
| Mean difference of the depth | | 0.0000008 m | | 0.00001 m |

Pictures differ by 0.000001 to 0.000009 in the mean, where white is 1. Water at rest stays at rest: its volume does not change by a bit. The movie above has 72.7 dB between the two. `tests/gpuriver.vel` compares the four planes, the flood, the rapids and ten pictures, among them the front, foam, spray, mist and a crack that fills. Of 352 changed signs and numbers in the kernels it notices 328. The others are limits that no scene reaches, such as the edge of the map, or change less than rounding does.

Of the river's own tests, `riverview`, with its arrival times, `riverflood`, `riverrapids`, `riverrock`, `riverair` and `riveroptics` pass with `--gpu`. `riverstone` and `riverlight` have limits for doubles: they stop at 9.1880436 in place of 9.1880438 and at the ninth digit of a light.

The programs of `tests/pyrofire`, `pyroair`, `pyroflare`, `pyroflame` and all `tracesmoke*` tests pass unchanged with `--gpu`.

The programs of `tests/liquidsolver`, `liquidsheet`, `liquidviscosity`, `liquidtension`, `liquidsolid` and `casesliquid` also pass unchanged with `--gpu`.

## Functions

- `packages/gpusolve` keeps the buffers and the list of kernels to run. `gpusolve.wanted()` says whether solvers should use the GPU, and `gpusolve.gone()` whether one of them had to leave it.
- `packages/gpuliquid` drives a step of the liquid: `gpuliquid.steps(mut w, dt, n)` returns false when the CPU has to do it.
- `packages/gpusurface` does the same for `fluidsurface.build`, `packages/gpuburst` for `tracesmokeburst.advance`, `packages/gpufire` for `pyrofire.advance` and `pyroair.advance`, `packages/gpuflare` for the detail and light of both, `packages/gpusteam` for the light in dense smoke and coupled steam, `packages/gpusprite` for sprites, and `packages/gpuriver` for rivers: `plane`, `flood`, `rapids` and `picture`.
- `liquidsolver.stepOn(mut w, dt, gpu)`, `fluidsurface.buildOn(c, o, workers, gpu)`, `tracesmokeburst.advanceOn(mut a, mut b, mut c, i, gpu)`, `pyrofire.advanceOn(mut f, age, gpu)`, `pyroair.advanceOn(mut f, age, gpu)`, `pyroflame.refineOn` and `scatterOn`, `pyroflare.refineOn`, `steamOn` and `dropletsOn`, `tracesmoke.bakeOn`, `tracesmokecone.fillOn` and `spreadOn`, `tracesmokeorder.fillOn`, and `tracesmokesolve.solveOn`, `givenOn` and `packOn` take the choice as an argument, for tests and tools.
- `native/mac/gpu_solve.m` runs the kernels.
- `native/mac/shaders/solve.py` makes kernels from the loops of the Vela packages. 44 of the liquid's 97 kernels come from there. Sums, sorting, springs in parallel and the pressure solver are written by hand in `solve_core.metal` and `solve_liquid_core.metal`. The surface has its own part in `solve_surface_core.metal`: the index of the particles, sums in fixed point that do not depend on the order of the threads, and the numbers of vertices. For the impact, 16 loops come from the packages, and `solve_burst_core.metal` has the multigrid solver on bricks. All 24 kernels of the fire and its light come from the packages. By hand is only how a kernel finds the two ticks around an age, in `solve_fire_core.metal`. The light in smoke and steam has 15 loops from the packages. `solve_steam_core.metal` adds the way down of the multigrid and the sums of the packets. The way of a sprite is the loop `particle.every`. `solve_sprite_core.metal` and `native/mac/gpu_sprite.m` paint them, adapted from Bloodshot's `particle.metal.inc` and `particle_mac.m`. All eight kernels of the river come from the packages. `solve_river_core.metal` has its noise on whole numbers with 32 bits, and the reading and writing of the recording.
- `native/mac/shaders/farcalls.py` finds calls that the GPU compiler gets wrong, see below.

**When a package behind these kernels changes:** commit the `solve_*.metal` files in `native/mac/shaders` with it. The build writes them anew, and `tests/gpuliquid.py` fails if one of them is out of date. If the generator cannot follow the new code, the CPU does that part and a line says which loop is the reason.

## A fault of the GPU compiler

macOS 27.2 with an M4 Pro compiles some calls wrong. Large functions stay apart from their callers (`far_call`), because copies would take Metal minutes to compile. If all calls of such a function in one kernel give an argument either one value that is the same for every thread or a constant, and the value comes first, all of them get that value:

```
float a = far(s, level), b = far(s, 2.f);    // b becomes far(s, level)
```

The river had it: water at the banks flowed up to 10% too fast or too slow, while its depth was right. Small programs that show it are easy to write, and Metal's own optimizer is not at fault: the code that it hands to the driver is right.

The cure is to inline those functions. `NEAR` in `solve.py` lists them. `farcalls.py` looks for the pattern in all kernels of the solvers, and `tests/gpuriver.py` runs it where Xcode has `xcrun metal`. With `--wide` it takes 20 s and looks at the path tracer, which has no such call. The kernels that were there before had it in one place, the walls of solids in the surface tension of liquids. That one worked all the same, because the calls stand behind a branch: with and without the cure, four splashes give the same bits. It is inlined now as well.

## Differences

- **Single precision:** the GPU has no doubles, so the divergence that is left is about ten times that of the CPU. It stays below the limit of the CPU's test.
- **Pressure:** conjugate gradients with one multigrid cycle for each round, in place of an incomplete Cholesky factor. It needs 9 to 11 rounds where the CPU needs 31 to 41.
- **Distances to the surface:** sweeps by color in place of sweeps in order. They differ by up to 5% of a cell, and in the test with a cup by 28% at one place.
- **Impact:** the GPU has a pool with just the bricks in use, because a film's pool of 60,000 bricks would take gigabytes. The air of new bricks is rounded to single precision, so that no water gets lost on the way to the GPU. After an interval on the GPU, words that a step only needs for itself keep what they had before.
- **Fire:** fields that a tick only needs for itself (`SCRATCH`, `EARLY` and `HALFWAY`) stay on the GPU, and the arrays of `pyrofire` and `pyroair` keep what they had there. Air higher than 512 cells stays on the CPU.
- **Light in steam:** packets add up in fixed point, so that the sums do not depend on the order of the threads.
- **Sprites:** the GPU paints on an empty layer in 32-bit floats, which then goes over the canvas of the CPU.
- **Rivers:** a chart whose recording does not come last, as `riverview.carve` puts it, stays on the CPU. Places are floats, so a map should lie near 0: at 100,000 m from it a float has steps of 8 mm. Bloodshot has the same limit.
- **Upstream** has its own Metal kernels for these solvers. Apart from the painting of sprites they are not used here, so that the CPU and the GPU follow the same Vela lines.

## Fine water: set `liquid.calm`

In a box of 64 x 64 x 64 cells a falling dam of water gains energy after about 0.7 s, on the CPU as well as on the GPU. On the CPU it reaches 70 m/s at frame 47, and its volume grows from 63 to 114 l. This comes with Bloodshot's method: the narrow band and affine motion together. `o[liquid.calm] = 1` prevents it. The setting is off by default, so that results stay as in Bloodshot. [fluids](fluids.md) explains it.

With the setting on the GPU, a dam of 69.9 l that starts with 141 J has 85 J left after 1.5 s of film, and between 67 and 71 l. That dam needs 559,000 particles at the start, so `o[liquid.mostParticles]` has to go above its 500,000.

`tests/gpuliquid.vel` compares a step with the setting on both processors.

## Thin steam, and a known fault under a sky

This is about coupled steam, `pyro.vapor` and `pyro.impact`, on both processors. Real plumes thin out to 1e-40 and less. `tracesmokesolve` once took that as steam, and its light from all sides became infinite, with and without a sky, or an impact became a million times too bright. It now has two limits that Bloodshot has:

- **What counts as steam:** Bloodshot stores the medium in floats of 16 bits, where up to 2^-25 (0.00000003) becomes 0. Such cells are open air here too. Each number of the medium is rounded on its own, in Bloodshot's unit. Across the plume below that drops at most 0.00000015 of optical depth for each number.
- **How far light spreads:** at most 65,000, from `ae_coupled_setup`. The length is one over the density, and with very long ones rounding errors grow with every cycle of the solver.

The limits changed the picture of one test, `tracesmokewhole`, by at most 0.009%. `tests/tracesmokewisps.vel` fails without either of them.

**Known fault:** steam under a sky is too dark. The solver ends after 20 cycles, as in Bloodshot, and by then hardly any light of the sky has spread through thin steam. White steam under an even sky has to reach 2.513 in every cell:

| After 20 cycles | Smallest cell | Median | Largest |
| --- | --- | --- | --- |
| The 65,000 only | 0.0045 | 0.0046 | 0.028 |
| The 2^-25 only | 0.00005 | 0.00014 | 0.024 |
| Both, as it is now | 0.0053 | 0.0055 | 0.029 |
| Both, with 16-bit floats all through the solver | 0.0053 | 0.0055 | 0.029 |
| Both, with grids down to one cell | 1.70 | 1.78 | 1.84 |

A test plume under a sky, with a sun, is 5.4% too dark on average, and single rows of its picture are off by up to 31% of the mean. The same plume without a sky is within 0.02%. Denser steam is 0 to 3% off.

The solver's coarsest grid has up to four cells on a side, and an even light hardly moves there. Grids down to one cell would fix most of it, but the result would then differ from Bloodshot's.

Bloodshot itself was not run for this. The fourth row imitates its 16-bit floats in our solver, and from that and its source it should have the same fault.

## Requests

None at the moment.

## Language gaps

- Vectors cannot go to an `extern fn`, so worlds pass through arrays in blocks of 262,144 words.
- Functions cannot return a vector.
- Packages cannot import each other in a circle, so `gpusurface` keeps its own list of the words of a prepared surface. `tests/gpusurface.vel` compares the two lists.
