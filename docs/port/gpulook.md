# The film look on the GPU

## State

Part of [gpu2d.md](gpu2d.md). See [PORT.md](../PORT.md) for the rules.

With `--gpu`, `grade.appleDarkBy`, `grade.cinemaBy`, `gradefilm.developBy` and
`gradefilm.displayBy` select the GPU from 16384 pixels up. The CPU remains the
default. The film and display paths now call the 39 kernels from `wip/look`.
**The new paths still need a Vela build and a run on Apple Silicon.** Shader
generation alone cannot check the pictures.

Each look sends one list of steps. A guarded film uses `gpucanvas.bring` and
`touched` to share pixels with the shutter. For other callers `gpulook.open`
and `close` copy the picture in and out, keeping the original for a CPU retry.

| Package | GPU work |
| --- | --- |
| `gpulook` | Buffers 96 to 122, table uploads, blur, resampling and blade filters |
| `grade` | Apple Dark and Cinema |
| `gradefilm` | Develop and display, lens, sensor, tone, titles and final grain |
| `gradebloom` | Pyramid, Gaussian glow and veil |
| `gradeaperture` | Meter, diffraction spikes, ghosts and glare |
| `gradeprint` | Spectral dispersion, layered halation and diffraction |

## Checks still needed on a Mac

1. Run `./velashot test gpulook grade gradebloom gradeaperture gradeprint gradegrain gradefilm gradelook gradetone published`. Check that the GPU actually ran in `out.txt`. A skipped test gives no evidence about the kernels.
2. Run `gpulook ROOT show` for distances. The test checks every named preset on scene and display images, custom optics, titles, stars and repeatability. It allows a maximum of one sRGB code and a mean below 0.02. The guarded test runs both new paths after a two-tap shutter.
3. Compare CPU frames of every look in [look.md](look.md) byte for byte with the version before the CPU loops were split. Check the grain pattern and meter with and without highlights.
4. Measure the crossover size and all looks with one core, ten processes and the GPU. The targets are about 10 ms a look and 60 frames a second for Copper Relay.

Separate calls to the individual passes, `gradelens`, `stagelens`, `gradefilm.curveBy` and `lutBy` still use the CPU.

## Earlier measurements of Apple Dark and Cinema

At 1920 x 1080 against one CPU core, with copying in and out:

| | CPU | GPU | Largest error of 255 | Mean error |
| --- | --- | --- | --- | --- |
| `appleDarkBy` | 919 ms | 4.7 ms | 1 | 0.00006 |
| `cinemaBy` | 592 ms | 1.6 ms | 1 | 0.00002 |
| Copper Relay, 150 frames, ten processes | 9.4 frames/s | 50 frames/s | 1 (four stills) | |

Other programs were using the Mac during these measurements. What is left of a Copper Relay frame is mostly painting. Without `--gpu`, four stills of it have the same bytes as before this work.

### Learned

- A missing device can cause a skip. One bad kernel stops all of them. After each change to the shaders, run `farcalls.py` and read the test's `out.txt`.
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
- `gpucanvas.bring` gives a buffer with the head, so `c[8 + i * 3]` stays right, but word 7 is not reliable there. `gpusolve.run` may defer the wait, so an error comes from `take`. A table that belongs to one step needs `gpusolve.fresh` before `load`.
