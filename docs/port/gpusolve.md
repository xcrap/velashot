# Simulations on the GPU

With `--gpu` a film solves its simulations on the Mac's GPU. The CPU solvers stay the default, and without `--gpu` their results are the same to the last bit as before. So far the liquid of `packages/liquidsolver` runs there. The surface around a liquid, impacts, sand and snow, fire and dust still run on the CPU.

A film needs no change. `liquidsolver.step` looks for `--gpu` itself.

## Coverage

| Part | State |
| --- | --- |
| Liquid with narrow band, sheets, surface tension (explicit and implicit), contact angles, adhesion, all viscosity models, solids and cups, impulses on solids | GPU |
| Surface of a liquid (`fluidsurface.build`) | CPU |
| Impact, sand, snow, mud, fire, dust, sprites | CPU |

If a Mac has no usable GPU, a package can no longer be translated, the memory runs out or the pressure solver breaks down, the CPU takes over with the world as it was before the step. A line names the reason, and all solvers then stay on the CPU for the rest of the run. The same happens in a forked process, because Metal does not survive a fork. The pass of `--render` that only checks the frames uses the CPU without a line.

## Speed

A dam of 0.26 x 0.42 x 0.64 m falls in a box of 64 x 64 x 64 cells, at 60 frames a second. The CPU column is the processor time of one core. The CPU solver has no version for several cores.

| Scene | Frames | CPU | GPU |
| --- | --- | --- | --- |
| Water, 100,000 particles, 1 to 8 substeps a frame | 8 | 15.7 s | 1.2 s |
| Honey, 100,000 particles, 1 to 3 substeps a frame | 4 | 4.8 s | 0.5 s |

A whole second of the water, 600 substeps with up to 500,000 particles, takes 15 s on the GPU and 897 s on the CPU. A substep takes about 25 ms, half of it for pressure. Other work ran on the machine during these measurements. The first run after a change of the kernels takes about a second longer, for Metal's compiler.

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

The programs of `tests/liquidsolver`, `liquidsheet`, `liquidviscosity`, `liquidtension`, `liquidsolid` and `casesliquid` also pass unchanged with `--gpu`.

## Functions

- `packages/gpusolve` keeps the buffers and the list of kernels to run. `gpusolve.wanted()` says whether solvers should use the GPU, and `gpusolve.gone()` whether one of them had to leave it.
- `packages/gpuliquid` drives a step of the liquid: `gpuliquid.steps(mut w, dt, n)` returns false when the CPU has to do it.
- `liquidsolver.stepOn(mut w, dt, gpu)` takes the choice as an argument, for tests and tools.
- `native/mac/gpu_solve.m` runs the kernels.
- `native/mac/shaders/solve.py` makes kernels from the loops of the Vela packages. 43 of the liquid's 96 kernels come from there. Sums, sorting, springs in parallel and the pressure solver are written by hand in `solve_core.metal` and `solve_liquid_core.metal`.

**When a liquid package changes:** commit `native/mac/shaders/solve_liquid.metal` with it. The build writes it anew, and `tests/gpuliquid.py` fails if it is out of date. If the generator cannot follow the new code, the CPU solves liquids and a line says which loop is the reason.

## Differences

- **Single precision:** the GPU has no doubles, so the divergence that is left is about ten times that of the CPU. It stays below the limit of the CPU's test.
- **Pressure:** conjugate gradients with one multigrid cycle for each round, in place of an incomplete Cholesky factor. It needs 9 to 11 rounds where the CPU needs 31 to 41.
- **Distances to the surface:** sweeps by color in place of sweeps in order. They differ by up to 5% of a cell, and in the test with a cup by 28% at one place.
- **Upstream** has its own Metal kernels for these solvers. They are not used here, so that the CPU and the GPU follow the same Vela lines.

## Known fault: fine water gains energy

In a box of 64 x 64 x 64 cells a falling dam of water gains energy after about 0.7 s, on the CPU as well as on the GPU. On the CPU it reaches 70 m/s at frame 47, and its volume grows from 63 to 114 l. The fault is in the solver itself and needs the narrow band and affine motion together. Until it is fixed, a film with fine water should set one of these:

- `o[liquid.band] = 0` fills the whole liquid with particles. This takes about four times as many of them.
- `o[liquid.affine] = 0` damps small whirls.

With either one the water stays below 6 m/s in the first splash and calms down after it. Boxes of 32 x 32 x 32 cells are calm with both.

## Requests

None at the moment.

## Language gaps

- Vectors cannot go to an `extern fn`, so worlds pass through arrays in blocks of 262,144 words.
- Functions cannot return a vector.
