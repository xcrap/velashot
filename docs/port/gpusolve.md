# Simulations on the GPU

With `--gpu` a film solves its simulations on the Mac's GPU. The CPU solvers stay the default, and without `--gpu` their results are the same to the last bit as before. So far the liquid of `packages/liquidsolver`, the surface of `packages/fluidsurface` and the impact of `packages/tracesmokeburst` run there. Sand and snow, fire and dust still run on the CPU.

A film needs no change. `liquidsolver.step`, `fluidsurface.build` and `tracesmokeburst.advance` look for `--gpu` themselves.

## Coverage

| Part | State |
| --- | --- |
| Liquid with narrow band, sheets, surface tension (explicit and implicit), contact angles, adhesion, all viscosity models, solids and cups, impulses on solids | GPU |
| Surface of a liquid (`fluidsurface.build`), ellipsoids and balls | GPU |
| Impact (`tracesmokeburst.advance`): exhaust, spray, steam and dust on both grids, solids, wind, vortices | GPU. The CPU finds the bricks that each interval needs and chooses the length of the steps |
| Sand, snow, mud, fire, dust, sprites | CPU |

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

The programs of `tests/liquidsolver`, `liquidsheet`, `liquidviscosity`, `liquidtension`, `liquidsolid` and `casesliquid` also pass unchanged with `--gpu`.

## Functions

- `packages/gpusolve` keeps the buffers and the list of kernels to run. `gpusolve.wanted()` says whether solvers should use the GPU, and `gpusolve.gone()` whether one of them had to leave it.
- `packages/gpuliquid` drives a step of the liquid: `gpuliquid.steps(mut w, dt, n)` returns false when the CPU has to do it.
- `packages/gpusurface` does the same for `fluidsurface.build`, and `packages/gpuburst` for `tracesmokeburst.advance`.
- `liquidsolver.stepOn(mut w, dt, gpu)`, `fluidsurface.buildOn(c, o, workers, gpu)` and `tracesmokeburst.advanceOn(mut a, mut b, mut c, i, gpu)` take the choice as an argument, for tests and tools.
- `native/mac/gpu_solve.m` runs the kernels.
- `native/mac/shaders/solve.py` makes kernels from the loops of the Vela packages. 43 of the liquid's 96 kernels come from there. Sums, sorting, springs in parallel and the pressure solver are written by hand in `solve_core.metal` and `solve_liquid_core.metal`. The surface has its own part in `solve_surface_core.metal`: the index of the particles, sums in fixed point that do not depend on the order of the threads, and the numbers of vertices. For the impact, 16 loops come from the packages, and `solve_burst_core.metal` has the multigrid solver on bricks.

**When a package behind these kernels changes:** commit the `solve_*.metal` files in `native/mac/shaders` with it. The build writes them anew, and `tests/gpuliquid.py` fails if one of them is out of date. If the generator cannot follow the new code, the CPU does that part and a line says which loop is the reason.

## Differences

- **Single precision:** the GPU has no doubles, so the divergence that is left is about ten times that of the CPU. It stays below the limit of the CPU's test.
- **Pressure:** conjugate gradients with one multigrid cycle for each round, in place of an incomplete Cholesky factor. It needs 9 to 11 rounds where the CPU needs 31 to 41.
- **Distances to the surface:** sweeps by color in place of sweeps in order. They differ by up to 5% of a cell, and in the test with a cup by 28% at one place.
- **Impact:** the GPU has a pool with just the bricks in use, because a film's pool of 60,000 bricks would take gigabytes. The air of new bricks is rounded to single precision, so that no water gets lost on the way to the GPU. After an interval on the GPU, words that a step only needs for itself keep what they had before.
- **Upstream** has its own Metal kernels for these solvers. They are not used here, so that the CPU and the GPU follow the same Vela lines.

## Fine water: set `liquid.calm`

In a box of 64 x 64 x 64 cells a falling dam of water gains energy after about 0.7 s, on the CPU as well as on the GPU. On the CPU it reaches 70 m/s at frame 47, and its volume grows from 63 to 114 l. This comes with Bloodshot's method: the narrow band and affine motion together. `o[liquid.calm] = 1` prevents it. The setting is off by default, so that results stay as in Bloodshot. [fluids](fluids.md) explains it.

With the setting on the GPU, a dam of 69.9 l that starts with 141 J has 85 J left after 1.5 s of film, and between 67 and 71 l. That dam needs 559,000 particles at the start, so `o[liquid.mostParticles]` has to go above its 500,000.

`tests/gpuliquid.vel` compares a step with the setting on both processors.

## Requests

None at the moment.

## Language gaps

- Vectors cannot go to an `extern fn`, so worlds pass through arrays in blocks of 262,144 words.
- Functions cannot return a vector.
- Packages cannot import each other in a circle, so `gpusurface` keeps its own list of the words of a prepared surface. `tests/gpusurface.vel` compares the two lists.
