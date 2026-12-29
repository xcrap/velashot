Sand, snow, mud and jelly on the GPU: finished but not published (29 December 2026).
The user decides whether they want it, because Bloodshot has it on the CPU only.

Where the files go
  gpumpm.vel             packages/gpumpm/gpumpm.vel
  mpm.hook.vel           packages/mpm/mpm.vel: only `step`, `stepOn` and two imports are new, compare first
  solve_mpm_core.metal   native/mac/shaders/
  solve.py               native/mac/shaders/: take over `stop`, `whole`, the steady steps of a counter,
                         "if t not in types" and the library 'mpm'. The rest of the live file is newer.
  gpu_solve.m            native/mac/: only mpm_source and its line in source_of
  gpumpm.vel, gpumpm.py  tests/ (gpumpm.vel exists twice here: see tests-gpumpm.vel)
  Then run native/mac/shaders/translate.py, which writes solve_mpm.metal.

What works
  Tests gpumpm (about 9 s), mpm, mpmshape and mpmmatter pass in my copy.
  A frame of 116,160 particles: dry sand 0.09 s against 9 to 11 s, snow 0.12 to 0.21 s against 14 to 37 s,
  mud 0.07 s against 7 to 8 s, jelly 0.06 s against 5 s, all on one core.
  Fourteen of the kernels that I broke on purpose were noticed by the test.

What is missing
  1. A proof that the test notices the fault of the Metal compiler (32023.928, M4 Pro). With the loops of
     mpmsvd.even inlined, mpmsvd.join loses its last row. solve_mpm_core.metal has a version without loops.
     My try did not count: the build made solve_mpm.metal new, because the old text had an old stamp in its
     third line. Put today's stamp into the faulty text (solve_mpm.first.metal) and run the test again.
  2. The part of docs/port/gpusolve.md: coverage, speed, how far the results part, functions, differences.
     Difference to name: a node exactly on the surface of a solid can count as inside on one processor only.
  3. The long comparison over a second of film (grainbench.vel).
  4. ARCHITECTURE.md: `gpumpm` in the row of gpusolve.
