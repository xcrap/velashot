# Sand, snow, mud and jelly on Metal

## Coverage

With `--gpu`, `mpm.step` delegates its substeps to `gpumpm`. The separate
`sand.step` model for rolling sand uses `gpusand` on slopes of at least
10,000 columns. Both keep the CPU as the default. The models derive from
the CPU code in [matter](matter.md). Bloodshot has no Metal solver for these
materials.

| Bloodshot source under src/sim | Metal work in Velashot |
| --- | --- |
| mpm/world.blood, solver.blood | Each substep deforms particles, transfers momentum to nodes, applies gravity, friction and collisions, and transfers velocity back to particles. |
| mpm/constitutive.blood, svd3.blood | Material response for dry and wet sand, snow, mud and jelly, including the singular value decomposition. |
| sand/slope.blood, slope_init.blood | Each sweep sends rolling sand, limits incoming flows and gathers sand. Open edges accumulate the material lost over every substep. Initialization, planning and the final report stay on the CPU. |

## Functions

Films keep using `mpm.step(mut w, dt)` and `sand.step(mut s, dt)`. Tests
can select a processor with `mpm.stepOn(mut w, dt, gpu)` or
`sand.stepOn(mut s, dt, gpu)`. The slope size threshold applies to both
entry points.

The MPM solver uses temporary [solver buffers](gpusolve.md) 0–5, scratch
62 and register 0. Moving solids use buffer 40 for interpolated poses.
See [deformable bodies](elastic.md) for the updated sand volume correction
and collider sweep. First each particle writes the quantities it would add
to a node. A prefix sum and a sort put particles in cell order, then in
particle order within each cell. Each node gathers those quantities from
the surrounding cells. This keeps additions in a fixed order even when GPU
threads finish in a different order. The CPU chooses the time step and
calculates the final report in doubles. A call uploads the world once and
keeps it on Metal across batches of 32 substeps. Only mutable particle
fields come back. In particular mass, volume, material and tint keep their
exact values.

The slope solver uses temporary buffers 0 and 1, scratch 62 and register
0. Each thread has its own 40 words for heights and facet slopes.
Independent passes share the grid. A final check validates the depths and
totals all losses before the three updated planes return to the CPU.

## Differences and checks

The GPU uses floats. Contact at the exact surface of a solid can round to
opposite sides on the two processors. Individual trajectories can separate.
The GPU clamps near-degenerate bases at float precision and expands the
small symmetric product in `mpmsvd.even` explicitly. With the original
nested loops the Metal compiler on an M4 Pro lost the last row written by
`mpmsvd.join`. An isolated build with those loops reproduced the fault.
The first dry sand comparison failed with 6,259 active nodes against 2,198
on the CPU.

Run `./velashot test gpumpm gpusand mpm mpmvolume sweep mpmmatter mpmsvd mpmshape sand sandsheet`.
The GPU tests check actual submissions, the command-line switch and forced
CPU fallback. They also compare two runs bit for bit, check MPM positions,
velocities, deformation, angular momentum, gravity and sticky contact,
and check volume conservation for open and closed slopes. The largest
depth difference after three sweeps of the 131 × 79 slope on this M4 Pro
was 0.000000503 m.

## Measurements

These measurements predate the 3ee755a sand volume and collider update.

One M4 Pro run, including transfers. The large case drops a block of
116,160 particles onto a ball in a 72 × 56 × 72 grid. Times cover the
first 1/24 s step and include GPU startup. The last column comes from a
second case with 2,816 particles in a 24 × 28 × 24 grid, falling onto a
45 mm radius ball. It measures the distance between mean particle
positions on CPU and GPU after 24 steps of 1/24 s each.

| Material | CPU, one core | Metal | Mean position difference at 1 s |
| --- | ---: | ---: | ---: |
| Dry sand | 10.505 s | 0.326 s | 0.0076 mm |
| Snow | 14.596 s | 0.202 s | 0.0309 mm |
| Mud | 8.212 s | 0.134 s | 0.0036 mm |
| Jelly | 5.046 s | 0.132 s | 0.0513 mm |

For a slope covered in sand, ten 17 ms steps after a warmup averaged
5.41 ms on CPU and 2.67 ms on Metal at 128 × 128. At 512 × 512 the
same comparison took 88.19 and 16.33 ms. A nearly empty 96 × 96 slope
was slightly faster on CPU, which guided the threshold.
