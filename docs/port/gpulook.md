# The film look on the GPU

## State

Last change: 29 December 2026. This is the part "look" of [gpu2d.md](gpu2d.md). The rules are there and in [PORT.md](../PORT.md). The work stopped in the middle of step 2 below.

### Done, in the main tree

`grade.appleDarkBy` and `grade.cinemaBy` run on the GPU with `--gpu`. `tests/gpulook` compares both processors and passes, as do `grade` and `published`.

| File | What it holds |
| --- | --- |
| `packages/gpulook/gpulook.vel` | Buffers 96 to 101. `open` and `close` are the only place that copies a canvas in and out. `fits`, `did`, `rows`, `real`, `blur` |
| `packages/grade/grade.vel` | The two looks. `appleOn` and `cinemaOn` run on the GPU without asking for `--gpu`, for tests. The loops became the functions `appleLight`, `appleRow`, `cinemaLight` and `cinemaRow` |
| `native/mac/shaders/solve_look_core.metal`, `solve_look_loops.py` | Their kernels and a Gaussian blur (`bell`, `smooth`). `solve_look.metal` is made from them |
| `tests/gpulook.vel`, `tests/gpulook.py` | The test. `gpulook ROOT show` prints the distances |

At 1920 x 1080 against one CPU core, with copying in and out:

| | CPU | GPU | Largest error of 255 | Mean error |
| --- | --- | --- | --- | --- |
| `appleDarkBy` | 919 ms | 4.7 ms | 1 | 0.00006 |
| `cinemaBy` | 592 ms | 1.6 ms | 1 | 0.00002 |
| Copper Relay, 150 frames, ten processes | 9.4 frames/s | 50 frames/s | 1 (four stills) | |

Other programs were using the Mac during these measurements. What is left of a Copper Relay frame is mostly painting. Without `--gpu`, four stills of it have the same bytes as before this work.

### Half done, in the branch wip/look

It builds, all 73 kernels compile, and `farcalls.py` finds no bad call. These tests pass: `gpulook grade gradebloom gradeaperture gradeprint gradegrain gradefilm gradelook gradetone published`.

**None of the 39 new kernels has run yet.** No package calls them, and `tests/gpulook` still covers only the two finished looks. They may be wrong.

| File | State |
| --- | --- |
| `solve_look_core.metal` | New kernels by hand: `across`, `along`, `padded`, `dim`, `tone`, `finish` (grain, dye clouds, paper), `comb`, `gather`, `meter`, `meterWide`, `meterDone`, `ghosts`, `layer`, `bright`, `shine` |
| `solve_look_loops.py` | New loops from `gradebloom`, `gradefilm`, `gradeaperture` and `gradeprint` |
| `gradebloom` | `extractRow`, `quarterRow`, `lowest`, `bentRow` split off |
| `gradefilm` | `bentRow` split off from `resampleRow` |
| `gradeaperture` | `spikesRow`, `glintRow`, `washRow`, `ghosts`, `ghost` split off |
| `gradeprint` | `prismRow`, `bands` split off |
| `gradegrain` | `cloudPlan` split off: the plan of the clouds without their tables |
| `looks.vel` | Measures looks on both processors: `looks apple cinema small apple`. Add each new look to `cpuRun` and `gpuRun` |

The splits should not change a picture without `--gpu`. The tests of these packages pass, but the pictures of the looks were not compared byte for byte. Do that before merging.

### Next steps

1. Compare every look of [look.md](look.md) without `--gpu`, before and after the splits. The bytes must be the same.
2. Write `gradefilm.developOn` and `displayOn`, which list the steps of all passes, and call them at the start of `developBy` and `displayBy` as `cinemaBy` does.
   - `developBy`: load, clean, print optics, glow, metered stop, scatter and veil, padded copy, lens and ambient light, bent glow, flares, falloff and sensor, tone, titles, finish, take.
   - `displayBy`: units, glow, disperse, ambient light, falloff, finish, units.
   - Start with `studio_neutral`, which has few passes. Add one pass at a time and compare after each.
3. Add every look to `tests/gpulook.vel`. The grain must have the identical pattern.
4. The passes when a film calls them alone, then `gradelens`, `stagelens`, `gradefilm.curveBy` and `lutBy`. Nothing is written for these.
5. Change to `gpucanvas` when it is in the main tree: `gpulook.open` becomes `bring`, `close` becomes `touched`.
6. Measure where a small picture is faster on the CPU. `gpulook.LEAST` (16384 pixels) is a guess.
7. Measure all looks with one core, ten processes and the GPU. The goal is below about 10 ms for each, and 60 frames a second for Copper Relay. Then write the coverage here.

### Learned

- **`ok gpulook` can mean that nothing ran.** If the library does not compile, the test prints `skipped` and passes. One bad kernel stops all of them. After each change to the shaders, run `farcalls.py` and read the test's `out.txt`.
- `gpulook` must not import a `grade` package, because they import it. Each package lists its own steps.
- A function that does row `y` becomes one kernel for all rows with `Loop('grade.appleRow', 0, layer='y none')`. `layer` wants a second name, and one that does not exist does no harm. `gpulook.rows` writes the arguments.
- Only `for` loops become kernels. The body of a `while` loop over a crew must be a function of its own.
- A kernel passes no struct. `gradelook.Bend` and `gradebloom.Knee` come in as numbers, and the function makes the struct.
- An array inside a kernel needs a fixed size. `gradebloom.expand` has a line buffer as wide as the picture, so `look_wing` works out each pixel instead.
- A kernel by hand can call any package function by its name with an underscore, such as `gradetone_ocio`, and `solve.py` translates it. Use that where the CPU has tables that rely on 64 bits, as in `gradetone` and `gradegrain`.
- `color.srgb` cannot be translated, because it can `fail`. `color_finite` has its own version for floats in the core.
- The meter of `gradeaperture` sums in doubles on the CPU. In floats the variance cancels, so `meter` finds the middle first and `meterWide` then measures around it.
- If a bent frame is off by more than 1 next to a highlight, work out the place as the pixel plus a small shift, so that the fraction keeps its digits.
- Metal does not survive a fork. With `--gpu`, the processes of a movie are programs started anew.
- A result cannot carry an array in Vela, so the caller makes the list of steps.
- `gpucanvas.bring` will give a buffer with the head, so `c[8 + i * 3]` stays right, but word 7 is not reliable there. `gpusolve.run` will no longer wait, so an error comes from `take`. A table that belongs to one step needs `gpusolve.fresh` before `load`.
